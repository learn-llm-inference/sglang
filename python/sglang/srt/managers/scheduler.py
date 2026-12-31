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
# ======================================================================="""A scheduler that manages a tensor parallel GPU worker."""

# ============================================================
# 【这个文件管什么】调度器：每一步决定跑哪些请求、调用模型、处理结果。
# 【在全局的位置】TokenizerManager → Scheduler → TpModelWorker（跑模型）
#                                              → DetokenizerManager（发结果）
# 【对照 nano-vllm】对应 Scheduler + LLMEngine.step()。
#   最大的不同：它是一个常驻进程，每张 GPU 一个，自己循环，不由外部一步步驱动。
# 【建议阅读顺序】
#   阶段 1：run_scheduler_process → _dispatch_event_loop_once（都在文件末尾）
#   阶段 2：Scheduler.event_loop_normal → get_next_batch_to_run
# 【第一遍可跳过】PD 分离、PP、dLLM、MLX、LoRA 管理、在线换权重等处理函数
# ============================================================

import dataclasses
import faulthandler
import logging
import math
import os
import signal
import sys
import time
from array import array
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    Any,
    Deque,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from sglang.srt.runtime_context import (
    SpawnRanks,
    attention_backends,
    get_context,
    get_device,
    get_disagg,
    get_exec,
    get_lora,
    get_memory,
    get_mm,
    get_model,
    get_observability,
    get_parallel,
    get_schedule,
    get_serving,
    get_spec,
    is_scheduler_io_rank,
    publish,
    spawn_world_rank,
)

from sglang.srt.utils.log_utils import suppress_noisy_warnings  # isort: skip

suppress_noisy_warnings()

import psutil  # isort: skip
import setproctitle
import torch
import torch.distributed
from torch.distributed import barrier

if TYPE_CHECKING:
    from torch.cuda import Stream as CudaStream

    from sglang.srt.model_executor.model_runner import ModelRunner

try:
    from sglang.kernels.ops.mamba.triton_ops import (
        initialize_mamba_selective_state_update_backend,
    )
except ImportError:
    initialize_mamba_selective_state_update_backend = None
import traceback

from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.configs.model_config import (
    ModelConfig,
    ModelImpl,
    is_deepseek_v4,
    is_minimax_sparse,
    is_unlimited_ocr_v2,
)
from sglang.srt.constrained.grammar_manager import GrammarManager
from sglang.srt.debug_utils.pr_fix_toggle import maybe_revert_pr_fix
from sglang.srt.disaggregation import role_switch
from sglang.srt.disaggregation.checksum import KvChecksumComputer
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    DecodeTransferQueue,
    SchedulerDisaggregationDecodeMixin,
)
from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
    DecodeKVCacheOffloadManager,
)
from sglang.srt.disaggregation.encoder.receiver import create_mm_receiver
from sglang.srt.disaggregation.kv_events import uses_dynamo_format
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import (
    MetadataBuffers,
    ReqToMetadataIdxAllocator,
    TransferBackend,
    decode_offloads_kvcache,
    get_dsa_seed_metadata_dim,
    prepare_abort,
)
from sglang.srt.distributed import bootstrap
from sglang.srt.distributed.parallel_state import (
    abort_distributed_environment,
    close_custom_all_reduce,
)
from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.hardware_backend.mlx.runtime import use_mlx
from sglang.srt.hf_transformers import (
    get_processor,
    get_tokenizer,
    get_tokenizer_from_processor,
)
from sglang.srt.layers.cp.base import get_cp_strategy, is_cp_sharded_padded
from sglang.srt.layers.cp.utils import from_cp_sharded
from sglang.srt.layers.dp_attention import get_dp_tp_group, require_mlp_sync
from sglang.srt.layers.layernorm_sp import is_muse_spark_architecture
from sglang.srt.layers.moe import initialize_moe_config
from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
from sglang.srt.lora.lora_drainer import LoRADrainer
from sglang.srt.lora.lora_overlap_loader import LoRAOverlapLoader
from sglang.srt.managers.deferred_output import ResponseCompletion
from sglang.srt.managers.disagg_service import maybe_create_ascend_config_store
from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
from sglang.srt.managers.io_struct import (
    AbortReq,
    ActiveRanksOutput,
    AddExternalCorpusReqInput,
    AddExternalCorpusReqOutput,
    AttachHiCacheStorageReqInput,
    AttachHiCacheStorageReqOutput,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    BeginWeightUpdateReqInput,
    CheckWeightsReqInput,
    ClearHiCacheReqInput,
    ClearHiCacheReqOutput,
    CloseSessionReqInput,
    ConfigureLoggingReq,
    ContinueGenerationReqInput,
    ControlAckOutput,
    DestroyWeightsUpdateGroupReqInput,
    DetachHiCacheStorageReqInput,
    DetachHiCacheStorageReqOutput,
    DumperControlReqInput,
    DumperControlReqOutput,
    EndWeightUpdateReqInput,
    ExpertDistributionReq,
    ExpertDistributionReqOutput,
    ExpertDistributionReqType,
    FinishReasonDict,
    FlushCacheReqInput,
    FreezeGCReq,
    GetHiCacheL3LayoutReq,
    GetHiCacheL3LayoutReqOutput,
    GetInternalStateReq,
    GetWeightsByNameReqInput,
    HealthCheckOutput,
    InitWeightsSendGroupForRemoteInstanceReqInput,
    InitWeightsSendGroupForRemoteInstanceReqOutput,
    InitWeightsUpdateGroupReqInput,
    ListExternalCorporaReqInput,
    ListExternalCorporaReqOutput,
    LoadLoRAAdapterFromTensorsReqInput,
    LoadLoRAAdapterFromTensorsReqOutput,
    LoadLoRAAdapterReqInput,
    LoadLoRAAdapterReqOutput,
    MMInputsProcessError,
    OpenSessionReqInput,
    PauseGenerationReqInput,
    PdRoleSwitchReqInput,
    PluginWeightUpdateReqInput,
    ProfileReq,
    ReleaseMemoryOccupationReqInput,
    ReleaseMemoryOccupationReqOutput,
    ReleaseUocrDocReqInput,
    RemoveExternalCorpusReqInput,
    RemoveExternalCorpusReqOutput,
    ResumeMemoryOccupationReqInput,
    RpcReqInput,
    RpcReqOutput,
    ScaleElasticEPReqInput,
    ScaleElasticEPReqOutput,
    SendWeightsToRemoteInstanceReqInput,
    SendWeightsToRemoteInstanceReqOutput,
    SetInternalStateReq,
    ShutdownReq,
    SlowDownReqInput,
    SlowDownReqOutput,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    UnloadLoRAAdapterReqInput,
    UnloadLoRAAdapterReqOutput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightsFromDistributedReqInput,
    UpdateWeightsFromIPCReqInput,
    UpdateWeightsFromTensorReqInput,
    UpdateWeightVersionReqInput,
    UpdateWeightVersionReqOutput,
    sock_send,
)
from sglang.srt.managers.load_snapshot import create_load_snapshot_writer
from sglang.srt.managers.min_free_slots_delayer import (
    MinFreeSlotsDelayer,
    resolve_min_free_slots,
)
from sglang.srt.managers.mm_utils import duplicate_pad_mm_input_ids
from sglang.srt.managers.multimodal_processor import get_mm_processor, import_processors
from sglang.srt.managers.overlap_utils import (
    RelayPayload,
    decide_needs_confidence_relay,
    decide_needs_cpu_seq_lens,
    resolve_forward_inputs,
)
from sglang.srt.managers.prefill_delayer import (
    PrefillDelayer,
    PrefillDelayerSinglePassExecutor,
    RecentPrefillBatchSizeTracker,
)
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.schedule_batch import (
    NextBatchPlan,
    Req,
    ScheduleBatch,
    retract_all,
)
from sglang.srt.managers.schedule_policy import (
    AddReqResult,
    PrefillAdder,
    SchedulePolicy,
    mamba_prefill_chunk_grid,
)
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.deferred_responses import (
    DeferredResponses,
)
from sglang.srt.managers.scheduler_components.dp_attn import (
    DRAIN_STATE_NO_LISTENER,
    MLP_SYNC_CARRIES_DRAIN_STATE,
    SchedulerDPAttnAdapter,
    should_skip_scheduler_all_gather,
)
from sglang.srt.managers.scheduler_components.dynamic_chunk_sizer import (
    DynamicChunkSizer,
)
from sglang.srt.managers.scheduler_components.exit_ledger import record_send
from sglang.srt.managers.scheduler_components.flush_wrapper import SchedulerFlushWrapper
from sglang.srt.managers.scheduler_components.gc_freezer import GCFreezer
from sglang.srt.managers.scheduler_components.idle_sleeper import (
    IdleSleeper,
    RustServerIdleSleeper,
)
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
    create_scheduler_watchdog,
)
from sglang.srt.managers.scheduler_components.ipc_channels import SchedulerIpcChannels
from sglang.srt.managers.scheduler_components.kv_events_publisher import (
    SchedulerKvEventsPublisher,
)
from sglang.srt.managers.scheduler_components.load_inquirer import SchedulerLoadInquirer
from sglang.srt.managers.scheduler_components.load_publisher import (
    SchedulerLoadPublisher,
)
from sglang.srt.managers.scheduler_components.logprob_result_processor import (
    SchedulerLogprobResultProcessor,
)
from sglang.srt.managers.scheduler_components.memory_usage import (
    combine_graph_memory_usage,
)
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    RECORD_STEP_TIME,
    PrefillStats,
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.new_token_ratio_tracker import (
    NewTokenRatioTracker,
)
from sglang.srt.managers.scheduler_components.output_streamer import (
    SchedulerOutputStreamer,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    SchedulerPoolStatsObserver,
)
from sglang.srt.managers.scheduler_components.profiler_manager import (
    SchedulerProfilerManager,
)
from sglang.srt.managers.scheduler_components.recv_skipper import (
    SchedulerRecvSkipper,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    ReqList,
    move,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.managers.scheduler_components.state_check import CheckPhase
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.managers.scheduler_input_blocker import SchedulerInputBlocker
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.utils import (
    EmbeddingBatchResult,
    GenerationBatchResult,
    allocate_distinct_stream,
    is_health_check_generate_req,
    is_war_barrier_enabled,
    make_abort_req,
    validate_input_length,
)
from sglang.srt.mem_cache import kv_cache_builder
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.capacity import shares_memory
from sglang.srt.mem_cache.common import checkpoint_kv_cache, storage_prefetch_end
from sglang.srt.mem_cache.events import KvEventLoraNames
from sglang.srt.mem_cache.kv.alloc.demand import window_retirement
from sglang.srt.mem_cache.kv.alloc.forward_steps import (
    ForwardLaunch,
    forward_steps_of,
)
from sglang.srt.mem_cache.kv_weight_version_tracker import KvWeightVersionTracker
from sglang.srt.mem_cache.static_kv_storage import StaticPoolShape, kv_storage_of
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.runner_utils.pool import prewarm_graph_pool_borrow
from sglang.srt.model_loader.utils import get_resolved_model_impl
from sglang.srt.models.unlimited_ocr_v2_support.admission import UocrPrefillAdder
from sglang.srt.models.unlimited_ocr_v2_support.decode_graph_io import (
    resolve_uocr_decode_graph_io,
)
from sglang.srt.models.unlimited_ocr_v2_support.scheduler_runtime import (
    UocrSchedulerRuntime,
)
from sglang.srt.multimodal.token_space_mm_process.registry import (
    register_token_space_models,
)
from sglang.srt.multimodal.transport.receive_budget import ReceiveFeatureBudget
from sglang.srt.observability.metrics_collector import SchedulerMetricsCollector
from sglang.srt.observability.req_time_stats import (
    flush_trace_batch,
    set_schedule_time_batch,
    set_time_batch,
)
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_GET_NEXT_BATCH,
    SCHEDULER_STAGE_IDLE,
    SCHEDULER_STAGE_PROCESS_BATCH_RESULT,
    SCHEDULER_STAGE_PROCESS_REQUESTS,
    SCHEDULER_STAGE_RUN_BATCH,
    scheduler_stage_method,
)
from sglang.srt.observability.startup_time import build_scheduler_startup_time
from sglang.srt.observability.trace import process_tracing_init, trace_set_thread_info
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.srt.platforms import current_platform
from sglang.srt.plugins import load_plugins
from sglang.srt.rust_server.server import (
    RustServer,
    claim_sigterm_before_compiles,
    drain_notify_name,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.session.session_controller import SessionController
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_utils import validate_dflash_request
from sglang.srt.speculative.dfly_validation import (
    dfly_targets_hy4_flash,
    validate_dfly_request,
)
from sglang.srt.speculative.eagle_utils import (
    get_draft_recurrent_hidden_state_spec_from_config,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_sampling_mask import (
    validate_spec_sampling_mask_request,
)
from sglang.srt.speculative.uno_validation import validate_uno_request
from sglang.srt.state_capturer.indexer_topk import destroy_global_indexer_capturer
from sglang.srt.state_capturer.routed_experts import destroy_global_experts_capturer
from sglang.srt.utils import (
    DynamicGradMode,
    configure_gc_logging,
    configure_logger,
    freeze_gc,
    get_available_gpu_memory,
    get_bool_env_var,
    get_int_env_var,
    is_cuda,
    is_hip,
    is_mps,
    kill_itself_when_parent_died,
    rank_consensus_checker,
    set_gpu_proc_affinity,
    set_random_seed,
    suppress_other_loggers,
    triton_load_watch,
)
from sglang.srt.utils.common import TypeBasedDispatcher
from sglang.srt.utils.device import async_d2h, async_h2d, is_confidential_compute, is_npu
from sglang.srt.utils.numa_utils import get_numa_node_if_available, numa_bind_to_node
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.srt.utils.weight_versions import record_weight_version_events

if is_mps():
    CudaStreamContext = nullcontext
    from sglang.srt.hardware_backend.mlx.scheduler_mixin import SchedulerMlxOverlapMixin
else:
    from torch.cuda import StreamContext as CudaStreamContext

    class SchedulerMlxOverlapMixin:
        pass


logger = logging.getLogger(__name__)

# Cap on rids printed per --log-schedule-decisions line.
_MAX_LOGGED_RIDS = 16


def _prewarm_hccl_group(device, group, device_module):
    warmup_tensor = torch.zeros(1, dtype=torch.int32, device=device)
    torch.distributed.all_reduce(warmup_tensor, group=group)
    device_module.synchronize()


_SCHEDULE_BATCH_FIELD_NAMES = tuple(f.name for f in dataclasses.fields(ScheduleBatch))

# Test retract decode for debugging purposes
TEST_RETRACT = envs.SGLANG_TEST_RETRACT.get()
TEST_RETRACT_INTERVAL = envs.SGLANG_TEST_RETRACT_INTERVAL.get()
TEST_RETRACT_NO_PREFILL_BS = envs.SGLANG_TEST_RETRACT_NO_PREFILL_BS.get()


STEP_MAX_US = 2_000_000
# Min wall-clock between load publishes on the stalled no-batch path, which
# spins on_idle without sleeping. Bounds the O(queue) get_loads for both the
# DP-balancing writer and the router-facing socket.
LOAD_STALL_REFRESH_S = 0.05


@dataclasses.dataclass(frozen=True)
class _MultimodalInputBroadcast:
    inputs: Optional[MultimodalInputs] = None
    error: Optional[str] = None


class _MultimodalInputProcessingError(RuntimeError):
    pass


def _accumulate_decode_moment(
    totals: list[float],
    batch_size: int,
    step_us: int,
    generated: int,
) -> None:
    if batch_size <= 0 or step_us <= 0:
        return
    b = float(batch_size)
    t = float(step_us)
    g = float(generated)
    totals[0] += 1.0
    totals[1] += b
    totals[2] += t
    totals[3] += b * b
    totals[4] += b * t
    totals[5] += g


_is_npu = is_npu()
_is_hip = is_hip()


class Scheduler(
    SchedulerDisaggregationDecodeMixin,
    SchedulerDisaggregationPrefillMixin,
    SchedulerPPMixin,
    SchedulerDllmMixin,
    SchedulerMlxOverlapMixin,
):
    """A scheduler that manages a tensor parallel GPU worker."""

    # [略过] 开了某种多卡分摊 KV 缓存的方式后，总容量是单卡的几倍。默认 1。
    # Logical-to-physical KV capacity ratio; defaults to 1 before pool init.
    kv_shard_widening: int = 1
    # [略过] 内嵌的 Rust 服务，默认没有。
    # Set by maybe_init_rust_server; a watchdog timeout reads it to dump. A
    # class-level default, so it reads as None before __init__ gets that far.
    rust_server: Optional[RustServer] = None
    # [略过] prefill 切成一段段时，每段长度要对齐到多少的倍数。None 表示不用对齐。
    # The alignment a truncated prefill chunk is cut to; None leaves it free.
    truncation_align_size: Optional[int] = None

    # 上次"卡住时上报"的时间。初值是负无穷，保证第一次一定会报。
    # Class-level default so on_idle's stall gate works even if a fork
    # overrides init_load_publisher (which would otherwise not set it).
    _last_stall_publish_ts: float = float("-inf")
    # [略过] 调试用：计算 KV 缓存的校验值。
    kv_checksum_computer: Optional[KvChecksumComputer] = None
    # [略过] 长文档 OCR 专用，其他模型都是 None。
    # Unlimited-OCR collaborators; None for every other model.
    uocr_runtime: Optional[UocrSchedulerRuntime] = None
    # [略过] 在前向之前补全输入 token，重叠调度时用（阶段 10）。
    resolve_forward_inputs = staticmethod(resolve_forward_inputs)
    # [略过] 是否把调度决定写到日志。
    # Class-level defaults so stub schedulers built via __new__ skip the log.
    log_schedule_decisions: bool = False
    # [略过] 上次没有选出请求时的原因，避免重复写日志。
    _last_empty_schedule_decision: Optional[Tuple[int, ...]] = None

    # 【干什么】创建调度器，把它需要的零件一个个准备好。
    # 【何时被调用】run_scheduler_process 里，每个调度器进程只调用一次，
    # 要等模型加载完才返回。
    # [图] 主要步骤（按执行顺序）：
    #        读取配置 ─▶ 建立多卡通信 ─▶ 连接 ZMQ ─▶ 分词器
    #          ─▶ init_model_worker  加载模型权重（最慢）
    #          ─▶ build_kv_cache     分配 KV 缓存
    #          ─▶ 运行状态、调度策略、重叠调度
    #          ─▶ 消息处理表、收发组件
    # [坑] 顺序不能随便换。例如 KV 缓存必须在模型加载之后分配：
    #      权重占了多少显存，才知道还剩多少可以给缓存。
    # [对照 nano-vllm] 相当于 LLMEngine、Scheduler、
    #                  ModelRunner 三者的 __init__ 合在一起。
    # 怎么读：先看懂上图中的几步；其余 init_xxx 大多是可选功能，知道名字就行。
    def __init__(
        self,
        # 启动参数。
        server_args: ServerArgs,
        # 各种地址和端口。
        port_args: PortArgs,
    ):
        # 记下开始时间，最后统计启动用了多久。
        # NOTE: KEEP THE FOLLOWING CODE STYLE for this function:
        # Keep __init__ as an orchestrator: sequence init_* and maybe_init_* calls
        # with minimal glue. Move substantial component-specific logic into
        # dedicated methods instead of adding inline blocks here.
        self.init_startup_timing_begin()
        # 标记：正在启动。
        self.is_initializing = True
        # 已经做过多少次前向。看门狗靠它判断调度器有没有卡住。
        # init_soft_watchdog starts a daemon thread that reads these on its first tick.
        self.forward_ct: int = 0
        # 心跳次数。在一步里等待太久时，用它告诉看门狗"我还活着"。
        # Beats while the scheduler waits inside a step (`feed_watchdog`).
        self.watchdog_heartbeats: int = 0
        # 到目前为止处理过多少个 prefill token。有一种排队策略用它衡量请求等了多久。
        # Prefill tokens processed so far; used as the aging axis for the HRRN scheduling policy. Reqs snapshot this at waiting_queue entry.
        self.processed_tokens_counter: int = 0
        # 正在执行的 batch，只给调试用。
        self.cur_batch_for_debug: Optional[ScheduleBatch] = None
        # 尽早启动"软看门狗"，这样启动过程卡住也能发现。
        self.init_soft_watchdog()

        # 保存启动参数。
        # Parse args
        self.server_args = server_args
        # 多卡通信用的端口。
        self.nccl_port = port_args.nccl_port
        # 排队策略：先来先服务，还是优先挑缓存命中多的，等等。
        self.schedule_policy = get_schedule().schedule_policy
        # 是否开启优先级调度。
        self.enable_priority_scheduling = get_schedule().enable_priority_scheduling
        # 没开优先级调度时，如果请求带了优先级，是否直接拒绝。
        self.abort_on_priority_when_disabled = (
            get_schedule().abort_on_priority_when_disabled
        )
        # 优先级的数字小的先执行，还是大的先执行。
        self.schedule_low_priority_values_first = (
            get_schedule().schedule_low_priority_values_first
        )
        # 优先级要高出多少，才允许抢占正在运行的请求。
        self.priority_scheduling_preemption_threshold = (
            get_schedule().priority_scheduling_preemption_threshold
        )
        # 是否开启 LoRA。
        self.enable_lora = get_lora().enable_lora
        # 是否边计算边加载 LoRA。
        self.enable_lora_overlap_loading = get_lora().enable_lora_overlap_loading
        # 一个 batch 里最多用几种 LoRA。
        self.max_loras_per_batch = get_lora().max_loras_per_batch
        # 是否开启重叠调度：GPU 计算时，CPU 同时准备下一步。默认开启，阶段 10 细讲。
        self.enable_overlap = (
            not get_schedule().disable_overlap_schedule and not use_mlx()
        )
        # [略过] 苹果 MLX 后端用的重叠调度。
        self.enable_overlap_mlx = (
            not get_schedule().disable_overlap_schedule and use_mlx()
        )
        # 是否不加载分词器。
        self.skip_tokenizer_init = get_serving().skip_tokenizer_init
        # 流式输出时，每生成几个 token 返回一次。
        self.stream_interval = get_serving().stream_interval
        # [略过] 用哪种投机解码算法（阶段 14）。
        self.spec_algorithm = SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        )
        # KV 缓存一页有多少个 token。1 表示按单个 token 管理。
        self.page_size = get_schedule().page_size
        # [略过] 是否开启 HiCache 多级缓存（阶段 13）。
        self.enable_hierarchical_cache = get_memory().enable_hierarchical_cache
        # [略过] 是否使用 LMCache（外部的 KV 缓存项目）。
        self.enable_lmcache = get_memory().enable_lmcache
        # [略过] 多轮会话专用的缓存。
        self.enable_session_radix_cache = get_memory().enable_session_radix_cache
        # [略过] HiCache 是否接了外部存储。
        self.enable_hicache_storage = get_memory().hicache_storage_backend is not None
        # [略过] 是否让外部程序管理缓存数据的读写。
        self.enable_unified_cache_external_linker = (
            get_memory().enable_unified_cache_external_linker
        )
        # [略过] PD 分离的 decode 端是否也用多级缓存。
        self.enable_decode_hicache = (
            get_disagg().disaggregation_decode_enable_radix_cache
            and self.enable_hierarchical_cache
        )
        # 一次最多从 ZMQ 收多少条请求。
        self.max_recv_per_poll = envs.SGLANG_SCHEDULER_MAX_RECV_PER_POLL.get()
        # [略过] 强制限制每条请求最多生成多少 token。
        self.max_new_tokens_limit = envs.SGLANG_MAX_NEW_TOKENS_LIMIT.get()
        # [略过] 是否使用 HiSparse（一种稀疏注意力的缓存方式）。
        self.enable_hisparse = get_memory().enable_hisparse
        # 是否开启注意力 DP。
        self.attn_dp_enabled = get_parallel().attn_dp_enabled
        # [略过] 是否把多种缓存放进同一块显存里管理。
        self.enable_unified_memory = get_memory().enable_unified_memory

        # 第 1 步：读取模型配置（层数、隐藏维度、上下文长度等）。
        # Init model configs
        self.init_model_config()

        # [略过] 昇腾显卡专用。
        # Init ZBAL, switch allocator should before any torch alloc action
        self.init_zbal_on_npu()

        # 第 2 步：建立多卡通信组。每张卡都要执行到这里，互相等到齐。
        bootstrap.init_parallel_runtime(
            server_args=server_args,
            device=get_device().device,
            dist_port=self.nccl_port,
        )
        # [略过] 按模型大小准备好 DP 通信用的缓冲区。
        bootstrap.init_layer_runtime(model_config=self.model_config)

        # 准备指标收集器。
        # Init metrics stats
        self.init_metrics_collector()

        # 第 3 步：连接 ZMQ，用来和主进程、detokenizer 收发消息。
        # Init inter-process communication
        self.init_ipc_channels(port_args)
        # 空闲时休眠，避免 CPU 一直空转。
        self.init_idle_sleeper()

        # 第 4 步：加载分词器。
        # Init tokenizer
        self.init_tokenizer()

        # [略过] MoE 和特殊量化用的设置。
        # Init moe config and GEMM config (FP8 GEMM, etc.)
        self.init_moe_gemm_config()

        # [略过] Mamba 类模型用的设置。
        # Init mamba backend
        self.init_mamba_backend()

        # [略过] 测试用。
        # Must precede init_model_worker: revert targets like _init_pools run during it,
        # so patching them afterwards is a no-op.
        maybe_revert_pr_fix()

        # 第 5 步：加载模型权重。这是启动中最慢的一步。
        # Launch a model worker and draft model worker if using speculative decoding
        self.init_model_worker()

        # 测试用：故意卡住，检查看门狗是否有效。
        if (t := envs.SGLANG_TEST_STUCK_SCHEDULER_INIT.get()) > 0:
            # 睡 t 秒。
            time.sleep(t)

        # [略过] 准备 LoRA 编号和名字的对照表。
        # Init cache and memory pool
        self.init_kv_event_lora_names()
        # 第 6 步：分配 KV 缓存，创建 radix tree。阶段 5、6 细讲，这里只看它返回什么。
        result = kv_cache_builder.build_kv_cache(
            # 启动参数。
            server_args=self.server_args,
            # 模型配置。
            model_config=self.model_config,
            # 模型执行器，从它那里知道还剩多少显存。
            tp_worker=self.tp_worker,
            # 一页多少个 token。
            page_size=self.page_size,
            # [略过] 投机解码算法。
            spec_algorithm=self.spec_algorithm,
            # 是否开启指标。
            enable_metrics=get_observability().enable_metrics,
            # [略过] 是否通知缓存变化，只由带头的 rank 发。
            enable_kv_cache_events=bool(
                get_observability().kv_events_config
                and get_parallel().pp_rank == 0
                and get_parallel().attn_tp_rank == 0
                and get_parallel().attn_cp_rank == 0
            ),
            # [略过] 通知用哪种格式。
            dynamo_kv_event_format=uses_dynamo_format(
                get_observability().kv_events_config
            ),
            # [略过] LoRA 名字表。
            kv_event_lora_names=self.kv_event_lora_names,
            # [略过] 是否开启多级缓存。
            enable_hierarchical_cache=self.enable_hierarchical_cache,
            # [略过] 草稿模型的多级缓存安排。
            hicache_draft_plan=(
                self.draft_worker.hicache_draft_plan
                if self.draft_worker is not None
                else None
            ),
            # [略过] 草稿模型的窗口范围。
            draft_window_reaches=(
                self.draft_worker.draft_window_reaches
                if self.draft_worker is not None
                else None
            ),
        )
        # [略过] 模型是否混用普通注意力和滑动窗口注意力。
        self.is_hybrid_swa = result.is_hybrid_swa
        # [略过] 模型是否混用注意力和 Mamba。
        self.is_hybrid_ssm = result.is_hybrid_ssm
        # [略过] 滑动窗口有多大。
        self.sliding_window_size = result.sliding_window_size
        # [略过] 普通注意力层能缓存多少 token。
        self.full_tokens_per_layer = result.full_tokens_per_layer
        # [略过] 滑动窗口层能缓存多少 token。
        self.swa_tokens_per_layer = result.swa_tokens_per_layer
        # 表格：每条请求的第 i 个 token，KV 存在哪个位置。
        self.req_to_token_pool = result.req_to_token_pool
        # 分配器：哪些位置空着、怎么分配和回收。
        self.token_to_kv_pool_allocator = result.token_to_kv_pool_allocator
        # 一页的大小，默认和 page_size 相同。
        self.logical_page_size = self.page_size
        # [略过] 用了上下文并行，每张卡只存一部分。
        if is_cp_sharded_padded():
            # [略过] 从整体看，一页要乘以卡数。
            self.logical_page_size *= get_cp_strategy().cp_size
        # [略过] 见类开头的 kv_shard_widening。
        self.kv_shard_widening = page_interleave_shard_size(
            self.token_to_kv_pool_allocator
        )
        # 是否关闭了前缀缓存。
        self.disable_radix_cache = result.disable_radix_cache
        # 前缀缓存，也就是 radix tree。阶段 6 细讲。
        self.tree_cache = result.tree_cache
        # [略过] 多级缓存。
        if self.enable_hierarchical_cache:
            # [略过] 负责在显存和内存之间搬数据的对象。
            cache_controller = self.tree_cache.cache_controller
            # [略过] 存在。
            if cache_controller is not None:
                # [略过] 让搬运等前向计算写完再开始。
                cache_controller.load_fence_stream = (
                    self.tp_worker.model_runner.forward_stream
                )
                # [略过] 同上，用于写出。
                cache_controller.write_fence_stream = (
                    self.tp_worker.model_runner.forward_stream
                )
        # 把启动后就不会变的数值写进指标，例如 KV 缓存容量。
        self.emit_metrics_constants()
        # [略过] 昇腾显卡专用。
        self.maybe_init_hccl_dp_prewarm()

        # [略过] 调试用的检查工具。
        if (c := self.tp_worker.model_runner.canary_manager) is not None:
            # [略过] 让它也检查 radix tree。
            c.attach_radix_cache(self.tree_cache)

        # [略过] HiSparse 用的协调器。
        self.init_hisparse_coordinator()

        # [略过] 记录"KV 搬运是否会等前向完成"。
        # Prefill read-done lets the schedule stream run ahead of the forward that
        # writes a stashed chunk. The cache controller's fence streams above order
        # its copies behind that forward; the decode offload controller has none.
        self.tp_worker.model_runner.kv_offload_fenced_on_forward_stream = (
            self.enable_hierarchical_cache
            and self.tree_cache.cache_controller is not None
            and not decode_offloads_kvcache()
        )

        # 第 7 步：创建等待队列、正在运行的 batch 等。调度的核心状态都在这里，
        # 阶段 2 细讲。
        # Init running status
        self.init_running_status()
        # 暂停状态，默认没有暂停。
        self.init_pause_state()

        # 长 prompt 切成一段段处理的设置（阶段 9）。
        # Init chunked prefill
        self.init_chunked_prefill()
        # [略过] 流水线并行时，自动调整每段的长度。
        self.maybe_init_dynamic_chunk_sizer()

        # [略过] 扩散语言模型用。
        # Init diffusion LLM
        self.init_diffusion_llm()

        # 指标报告器：定期写日志、更新指标。
        self.init_metrics_reporter()
        # 各阶段耗时的统计对象。
        self.scheduler_stage_metrics = self.metrics_reporter.scheduler_stage_metrics

        # [略过] 向外通知"KV 缓存有变化"的组件。
        # The Rust frontend snapshots local KV-event discovery metadata while it
        # builds its typed server info, so the publisher must exist before the
        # frontend starts.
        self.init_kv_events_publisher()

        # 第 8 步：创建排队策略，以及"预计每条请求还会生成多少 token"的估计值。
        # Init schedule policy and new token estimation
        self.init_schedule_policy()

        # 看门狗等几个小组件。
        # Init watchdog, memory saver, input blocker and recv skipper
        self.init_watch_dog_memory_saver_input_blocker()

        # 性能分析工具。
        # Init profiler
        self.init_profiler()

        # [略过] 启动内嵌的 Rust 服务，默认不用。
        # Start the embedded Rust frontend (rank 0). Must precede
        # init_disaggregation: on PD prefill the rust api listener also serves
        # the KV bootstrap registry, and the KVManagers built there register to
        # it synchronously. (The listener is bound synchronously inside launch,
        # so the registry is accepting once this returns.) Must also precede
        # the request receiver, which reads self.recv_from_tokenizer to pick
        # its ingress transport.
        self.maybe_init_rust_server(port_args)

        # [略过] PD 分离（阶段 12）。
        # Init prefill-decodedisaggregation
        self.init_disaggregation()

        # 重叠调度需要的队列和 GPU stream（阶段 10）。
        # Init overlap schedule
        self.init_overlap()

        # [略过] 长文档 OCR 专用。
        # Init Unlimited-OCR document-window hooks and crop transfer
        self.maybe_init_uocr_runtime()

        # [略过] N-gram embedding 专用。
        # Init Ngram Embedding
        self.maybe_init_ngram_embedding()

        # [略过] 要求每次结果完全相同时用，会设置每段长度的对齐。
        # Init prefill kv split size when deterministic inference is enabled with various attention backends
        self.init_deterministic_inference_config()
        # [略过] 稀疏注意力要求的对齐。
        self.init_dsa_kpool_truncation_align()
        # [略过] Mamba 要求的对齐。
        self.init_mamba_truncation_align()
        # [略过] 检查对齐值不能大于每段的长度，否则请求会永远排队。
        self.check_truncation_align_fits_chunk()

        # 负责更新权重的组件。
        self.init_weight_updater()

        # 第 9 步：建立"消息类型 → 处理函数"的对照表。必须在上面的组件之后，
        # 因为要用到它们的方法。
        # Init request dispatcher
        self.init_request_dispatcher()

        # [略过] 让用不同 LoRA 的请求轮流得到执行机会。
        # Init LoRA drainer for fair scheduling
        self.init_lora_drainer()

        # [略过] 边计算边加载 LoRA 的组件。
        # Init LoRA overlap loader
        self.init_lora_overlap_loader()

        # [略过] 按格式输出（JSON 等）的组件（阶段 14）。
        # Init the grammar backend for constrained generation
        self.init_grammar_manager()

        # [略过] 测试用。
        self.maybe_init_scripted_scheduler_hook()

        # [略过] 限制图片特征占用的显存。
        self.maybe_init_mm_feature_receive_budget()

        # 注意力 DP 用的组件：让各个 DP 副本步调一致（阶段 11）。
        self.init_dp_attn_adapter()

        # 统计 KV 缓存用了多少。
        self.init_pool_stats_observer()

        # 检查有没有内存泄漏：空闲时，所有 KV 位置都应该已经归还。
        self.init_invariant_checker()
        # 空闲时减少垃圾回收开销的组件。
        self.init_gc_freezer()

        # [略过] 向外部路由器报告负载。
        self.init_load_publisher()

        # 统计本调度器有多忙，供 DP 分配请求时参考。
        self.init_load_inquirer()

        # [略过] 记录每段 KV 是用哪个版本的权重算的。
        self.init_kv_weight_version_tracker()

        # 第 10 步：把结果发给 detokenizer 的组件。
        self.init_output_streamer()

        # [略过] beam search 用。
        self.init_beam_coordinator()

        # 负责结束请求并释放它占用的资源。
        self.init_request_retirer()

        # [略过] 有些结果要等别的事情完成才能发出，暂存在这里。
        self.init_deferred_responses()

        # 接收请求并广播给所有卡的组件（阶段 1 已经读过）。
        self.init_request_receiver()

        # [略过] PD 分离的 decode 端把 KV 搬到内存的组件。
        self.maybe_init_decode_offload_manager()

        # 处理前向结果的组件：接上新 token、判断是否结束（阶段 2）。
        self.init_batch_result_processor()

        # 查询和修改内部状态的组件。
        self.init_internal_state()

        # [略过] 调试用：检查各张卡的调度结果是否一致。
        self.init_rank_consensus_checker()

        # 启动完成。
        self.is_initializing = False
        # 统计各步骤用了多少时间。
        self.init_startup_timing_summary()

    # 【干什么】记下启动的开始时间。
    def init_startup_timing_begin(self) -> None:
        # perf_counter 适合计算时间差。
        self.scheduler_startup_begin = time.perf_counter()

    # 【干什么】汇总启动各步骤的耗时。
    def init_startup_timing_summary(self) -> None:
        # 组装耗时信息。
        self.startup_time = build_scheduler_startup_time(
            target_load_weight=self.tp_worker.weight_load_time,
            draft_load_weight=(
                0.0 if self.draft_worker is None else self.draft_worker.weight_load_time
            ),
            kv_cache_allocation=self.kv_cache_allocation_time,
            scheduler_e2e=time.perf_counter() - self.scheduler_startup_begin,
            target_cuda_graph=self.tp_worker.graph_time_usage,
            draft_cuda_graph=(
                None
                if self.draft_worker is None
                else self.draft_worker.graph_time_usage
            ),
        )
        # [略过] 有内嵌的 Rust 服务。
        if self.rust_server is not None:
            # [略过] 也告诉它。
            self.rust_server.set_startup_time(self.startup_time)

    def maybe_init_hccl_dp_prewarm(self) -> None:
        if not (
            _is_npu
            and is_deepseek_v4(self.tp_worker.model_runner.model_config.hf_config)
        ):
            return

        parallel = get_parallel()
        tp_group = parallel.tp_group
        rank = (
            parallel.dp_rank if parallel.dp_rank is not None else tp_group.rank_in_group
        )
        logger.info("HCCL DP prewarm start: rank=%s", rank)
        _prewarm_hccl_group(
            device=tp_group.device,
            group=tp_group.device_group,
            device_module=tp_group.device_module,
        )
        logger.info("HCCL DP prewarm done: rank=%s", rank)

    def init_zbal_on_npu(self):
        if _is_npu:
            from sglang.srt.hardware_backend.npu.utils import init_zbal

            if get_parallel().pp_size > 1:
                logger.error("only zbal mix mode support pp_size > 1!")
            init_zbal(
                get_parallel().tp_size, get_device().gpu_id, get_parallel().tp_rank
            )  # only switch allocator if is mix mode

    # 【干什么】读取模型配置。
    def init_model_config(self):
        # 根据启动参数解析，例如读取模型目录里的 config.json。
        self.model_config = ModelConfig.from_server_args(self.server_args)
        # [略过] 昇腾显卡。
        if _is_npu:
            # make sure the page size is not larger than block_size and chunked_prefill_size on NPU backend
            # the npu backend request the defined page size to be no larger than block_size and chunked_prefill_size
            from sglang.srt.dllm.config import DllmConfig

            # [略过] 扩散语言模型的配置。
            self.dllm_config = (  # For diffusion LLM
                DllmConfig.from_server_args(self.server_args)
                if get_exec().dllm.dllm_algorithm is not None
                else None
            )

    # 【干什么】创建指标收集器。
    def init_metrics_collector(self) -> None:
        # 创建。只有部分 rank 会真正输出指标，具体由它自己判断。
        self.metrics_collector_context = SchedulerMetricsCollector.init_new(
            server_args=self.server_args,
            enable_priority_scheduling=self.enable_priority_scheduling,
            enable_lora=self.enable_lora,
            enable_hierarchical_cache=self.enable_hierarchical_cache,
        )
        # 取出收集器，后面经常用。
        self.metrics_collector = self.metrics_collector_context.collector

    # 【干什么】建立本调度器和其他进程之间的 ZMQ 连接。
    # 【何时被调用】Scheduler.__init__ 里。
    def init_ipc_channels(self, port_args: PortArgs):
        # 判断自己是不是"带头"的 rank，只有它负责收发消息。不开 DP 时就是 rank 0。
        is_rank_zero = is_scheduler_io_rank()
        # 创建所有通道。具体连线见 ipc_channels.py。
        self.ipc_channels = SchedulerIpcChannels.create(
            # 各条链路的地址。
            port_args=port_args,
            # 不是带头的 rank，得到的大多是 None。
            is_rank_zero=is_rank_zero,
            # 跳过分词时，输出直接送回主进程，不经过反分词进程。
            # The snapshot taken at construction, not a second bag read: this
            # scheduler gates its tokenizer init on the same value, and the two
            # must not be able to disagree.
            skip_tokenizer_init=self.skip_tokenizer_init,
            # 是否要发送指标：首先总开关要打开，
            metrics_enabled=get_observability().enable_metrics
            # 并且满足下面两条之一：
            and (
                # 自己是组里的第一张卡，
                get_parallel().attn_tp_rank == 0
                # 或者用户要求所有卡都上报。
                or get_observability().enable_metrics_for_all_schedulers
            ),
            # [略过] 测试用的脚本化运行时，默认关闭。
            enable_scripted_runtime=envs.SGLANG_TEST_SCRIPTED_RUNTIME.get(),
        )

        # 负载快照的写入器，先设为空。
        self.load_snapshot_writer = None
        # 先设为空，不带头的 rank 会一直保持 None。
        self.recv_from_tokenizer = None

        # 不带头的 rank 到此为止。
        if not is_rank_zero:
            # 它们的请求靠广播得到，不需要连接。
            return

        # 取出接收请求用的 socket，方便后面直接使用。
        self.recv_from_tokenizer = self.ipc_channels.recv_from_tokenizer
        # 自己是第几份 DP 副本；没有 DP 时当作 0。
        dp_rank = get_parallel().dp_rank if get_parallel().dp_rank is not None else 0
        try:
            # 定期公布自己有多忙（正在跑几个请求、排队几个），供外部查询和负载均衡。
            self.load_snapshot_writer = create_load_snapshot_writer(
                # 通信地址。
                port_args,
                # 总共有几份副本。
                get_parallel().num_dp_ranks,
                # 自己是第几份。
                dp_rank,
                # 每隔多少次更新一次。
                publish_interval=get_observability().load_snapshot_publish_interval,
            )
        # 失败也不影响推理，只打一条警告。
        except Exception as e:
            logger.warning("load snapshot writer init failed: %s", e)

    # 【干什么】创建"空闲休眠"组件。
    def init_idle_sleeper(self) -> None:
        # 只有带头的 rank 收消息，所以只有它需要。并且用户要打开 sleep_on_idle。
        if (
            get_parallel().pp_rank == 0
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
            and get_device().sleep_on_idle
        ):
            # 创建。
            self.idle_sleeper = IdleSleeper(
                sockets=[
                    self.ipc_channels.recv_from_tokenizer,
                    self.ipc_channels.recv_from_rpc,
                ],
                can_empty_cache=lambda: not self.pause_state.paused,
            )
        # 其他情况。
        else:
            # 不休眠。空闲时也一直检查新消息，延迟更低，但会占满一个 CPU 核。
            self.idle_sleeper = None

    # 【干什么】把本调度器的负载写出去，DP 分配请求时会用到。
    def publish_load_snapshot(self, force: bool = False):
        """Returns the LoadSnapshot it published, or None when disabled,
        throttled, or failed — so co-located sinks (the router-facing load
        publisher) can reuse it instead of walking the queues again."""
        # 负责写的对象。
        writer = self.load_snapshot_writer
        # 没有开启。
        if writer is None:
            # 不用做。
            return None
        # 不是强制发布。
        if not force:
            # 计数加 1。
            writer.publish_counter += 1
            # 还没到次数。每隔几次才写一次，减少开销。
            if writer.publish_counter < writer.publish_interval:
                # 这次不写。
                return None
        # 计数清零。
        writer.publish_counter = 0
        try:
            # 统计当前负载。
            load = self.load_inquirer.get_loads()
            # 写出去。
            writer.write(load)
            # 返回，别的地方可以直接用。
            return load
        # 出错了。只打印警告，不影响调度。
        except Exception as e:
            logger.warning("load snapshot publish failed: %s", e)
            # 返回 None。
            return None

    # 【干什么】加载分词器。调度器主要用它判断停止条件和限制输出格式，
    # 不负责给 prompt 分词。
    def init_tokenizer(self):
        # 启动参数。
        server_args = self.server_args
        # 是不是生成模型（否则是向量模型）。
        self.is_generation = self.model_config.is_generation

        # 用户要求不加载。
        if self.skip_tokenizer_init:
            # 都设为 None。
            self.tokenizer = self.processor = None
        # 需要加载。
        else:
            # 支持图片等的模型。
            if self.model_config.is_multimodal:
                # 加载 processor，它同时包含分词器和图片处理器。
                self.processor = get_processor(
                    get_serving().tokenizer_path,
                    tokenizer_mode=get_serving().tokenizer_mode,
                    trust_remote_code=get_model().trust_remote_code,
                    revision=get_model().revision,
                    image_processor_backend=get_mm().image_processor_backend,
                    tokenizer_backend=get_serving().tokenizer_backend,
                    model_name=get_model().model_path,
                )
                # 从里面取出分词器。
                self.tokenizer = get_tokenizer_from_processor(self.processor)
            # 纯文本模型。
            else:
                # 只加载分词器。
                self.tokenizer = get_tokenizer(
                    get_serving().tokenizer_path,
                    tokenizer_mode=get_serving().tokenizer_mode,
                    trust_remote_code=get_model().trust_remote_code,
                    revision=get_model().revision,
                    tokenizer_backend=get_serving().tokenizer_backend,
                )

        # [略过] 图片处理器，默认没有。
        # Load multimodal processor for M-RoPE fallback computation.
        self._mm_processor = None
        # [略过] 需要时才加载：用来计算图片模型的特殊位置编码。
        if (
            self.model_config.is_multimodal
            and self.processor is not None
            and not get_disagg().language_model_only
        ):
            try:
                # [略过] 导入所有处理器。
                import_processors("sglang.srt.multimodal.processors")
                # [略过] 登记相关的模型。
                register_token_space_models()
                # [略过] 创建处理器。
                self._mm_processor = get_mm_processor(
                    self.model_config.hf_config,
                    server_args,
                    self.processor,
                    "default",
                    skip_mm_pool=True,
                )
            # [略过] 失败时只警告，不影响启动。
            except Exception:
                logger.warning(
                    "Failed to load multimodal processor in scheduler; "
                    "M-RoPE fallback will not be available."
                )

        # 会输出"思考内容"的模型（例如 DeepSeek-R1）。
        if get_serving().reasoning_parser and self.tokenizer:
            # 创建解析器，用来区分思考内容和正式回答。
            reasoning_parser = ReasoningParser(
                model_type=get_serving().reasoning_parser,
                stream_reasoning=False,
                tokenizer=self.tokenizer,
            )
            # 找到"思考结束"标记对应的 token id，例如 </think>。
            think_end_ids = reasoning_parser.detector.get_think_end_token_ids(
                self.tokenizer
            )
            # 找到了。
            if think_end_ids:
                # 记到模型配置里，后面判断是否还在思考时会用。
                self.model_config.think_end_ids = think_end_ids
                # [略过] 有些模型会自己输出"思考开始"标记，也记下来。
                self.model_config.self_opened_think_start_ids = (
                    reasoning_parser.detector.get_self_opened_think_start_token_ids(
                        self.tokenizer
                    )
                )
            # 没找到，打印警告。
            else:
                logger.warning(
                    "Reasoning parser think_end_token %r could not be encoded; "
                    "grammar-gated reasoning is disabled.",
                    reasoning_parser.detector.think_end_token,
                )

            # [略过] 允许用户自己选择的"思考结束"标记。
            selectable_tokens = getattr(
                reasoning_parser.detector,
                "request_selectable_think_end_tokens",
                (),
            )
            # [略过] 有。
            if selectable_tokens:
                # [略过] 存放结果。
                selectable_sequences = []
                # [略过] 逐个处理。
                for end_token in selectable_tokens:
                    # [略过] 变成 token id。
                    token_ids = self.tokenizer.encode(
                        end_token, add_special_tokens=False
                    )
                    # [略过] 没有结果。
                    if not token_ids:
                        # [略过] 报错。
                        raise ValueError(
                            f"Request-selectable reasoning terminator {end_token!r} "
                            "could not be encoded"
                        )
                    # [略过] 加入结果。
                    selectable_sequences.append(token_ids)
                # [略过] 去重后保存。dict.fromkeys 去重的同时能保持顺序。
                self.model_config.request_selectable_think_end_id_sequences = [
                    list(sequence)
                    for sequence in dict.fromkeys(
                        tuple(sequence) for sequence in selectable_sequences
                    )
                ]

    def init_mamba_backend(self) -> None:
        if initialize_mamba_selective_state_update_backend is not None:
            initialize_mamba_selective_state_update_backend(self.server_args)

    def init_moe_gemm_config(self):
        # Use the language config already normalized by ModelConfig. Multimodal
        # wrappers expose it under different attributes (for example,
        # ``text_config`` or ``llm_config``).
        config_to_check = self.model_config.hf_text_config

        # Different MoE architectures expose the per-token expert count under
        # different attribute names (e.g. Gemma4 uses ``top_k_experts``,
        # LongCat-2.0 uses ``moe_topk``).
        moe_topk_attrs = (
            "num_experts_per_tok",
            "num_experts_per_token",
            "top_k_experts",
            "moe_top_k",
            "moe_topk",
        )
        if any(hasattr(config_to_check, attr) for attr in moe_topk_attrs):
            initialize_moe_config()

        # Initialize GEMM-related configuration for FP8 and FP4 backends.
        initialize_fp8_gemm_config()
        initialize_fp4_gemm_config()
        initialize_bf16_gemm_config()

        # This must be called after initialize_moe_config
        self.require_mlp_sync = require_mlp_sync()

    def init_tp_model_worker(self):
        worker_kwargs = dict(
            server_args=self.server_args,
            gpu_id=get_device().gpu_id,
            nccl_port=self.nccl_port,
        )

        # FIXME: move tp worker's init logic outside of the scheduler.
        if use_mlx():
            from sglang.srt.hardware_backend.mlx.tp_worker import MlxTpModelWorker

            self.tp_worker = MlxTpModelWorker(**worker_kwargs)
        else:
            from sglang.srt.managers.tp_worker import TpModelWorker

            self.tp_worker = TpModelWorker(**worker_kwargs)

    def maybe_init_draft_worker(self):
        if self.spec_algorithm.is_none():
            self.draft_worker = None
            self.external_corpus_manager = None
            return

        if (
            envs.SGLANG_ENABLE_PP_SPEC.get()
            and get_parallel().pp_size > 1
            and get_parallel().pp_rank != get_parallel().pp_size - 1
        ):
            # PP+spec: the draft model (MTP layer) needs final hidden states and
            # the lm_head, both of which live on the last PP stage only.
            self.draft_worker = None
            self.external_corpus_manager = None
            return

        # Launch a draft worker for speculative decoding. It builds its draft
        # from this process's own config: what differs for the draft — the
        # target's context length, the draft load format, its attention backend
        # — is resolved per runner, not on a config copy.
        draft_worker_kwargs = dict(
            server_args=self.server_args,
            gpu_id=get_device().gpu_id,
            nccl_port=self.nccl_port,
            target_worker=self.tp_worker,
        )

        DraftWorkerClass = self.spec_algorithm.create_worker(self.server_args)
        self.draft_worker = DraftWorkerClass(**draft_worker_kwargs)

        if self.spec_algorithm.is_ngram():
            from sglang.srt.speculative.external_corpus_manager import (
                ExternalCorpusManager,
            )

            self.external_corpus_manager = ExternalCorpusManager(
                self.draft_worker,
                self.ipc_channels.send_to_tokenizer.send_output,
            )
        else:
            self.external_corpus_manager = None

    def init_target_memory_pool(self):
        """Allocate target KV cache pools if they have not been allocated yet."""
        if (
            self.tp_worker.model_runner.memory_pool_config is not None
            and self.tp_worker.model_runner.req_to_token_pool is not None
            and self.tp_worker.model_runner.token_to_kv_pool_allocator is not None
        ):
            return
        preloaded_weights_bytes = self.tp_worker.preloaded_weights_bytes
        if self.draft_worker is not None:
            preloaded_weights_bytes += self.draft_worker.preloaded_weights_bytes
        self.tp_worker.model_runner.account_preloaded_weights(preloaded_weights_bytes)
        self.tp_worker.alloc_memory_pool(
            draft_parallel_layout=(
                self.draft_worker.draft_parallel_layout
                if self.draft_worker is not None
                else None
            )
        )

    def init_memory_pools(self):
        """Allocate KV cache pools for target and draft workers."""
        self.init_target_memory_pool()
        # Lands the retraction backend on the disagg bag before the draft
        # worker's HiCache plan reads it.
        kv_cache_builder.resolve_decode_retraction_backup(tp_worker=self.tp_worker)
        if self.draft_worker is not None:
            pool, allocator = self.tp_worker.get_memory_pool()
            self.draft_worker.alloc_memory_pool(
                memory_pool_config=self.tp_worker.model_runner.memory_pool_config,
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=allocator,
            )
            self.draft_worker.init_hicache_draft_plan()

    def init_all_attention_backends(self):
        """Initialize attention backends for all workers."""
        self.tp_worker.init_attention_backends()
        if self.draft_worker is not None:
            self.draft_worker.init_attention_backends()

    # Not DynamicGradMode: tensors created under inference mode here could not
    # be written in place by the no_grad disagg event loops.
    @torch.no_grad()
    def init_all_cuda_graphs(self):
        """Capture cuda graphs for all workers."""
        self.tp_worker.init_cuda_graphs()
        if self.draft_worker is not None:
            self.draft_worker.init_cuda_graphs()

    def init_model_worker(self):
        # Load model weights.
        self.init_tp_model_worker()
        if get_model().is_startup_weight_load_overlap:
            self.tp_worker.start_startup_weight_load()
        self.maybe_init_draft_worker()

        # Prepare KV cache pools for all workers
        tic = time.perf_counter()
        self.init_memory_pools()
        self.kv_cache_allocation_time = time.perf_counter() - tic
        if self.enable_unified_memory:
            # The first compaction move must not happen while serving with a
            # full pool (see Band.prewarm_compaction); prewarm it
            # before graph capture and KV sizing account for its memory.
            self.tp_worker.model_runner.token_to_kv_pool_allocator.prewarm_compaction()

        self.init_all_attention_backends()
        self.init_all_cuda_graphs()

        model_runner = self.tp_worker.model_runner
        if model_runner.token_to_kv_pool.post_capture_active:
            kv_cache_builder.prepare_hicache_staging(
                tp_worker=self.tp_worker,
                draft_plan=(
                    self.draft_worker.hicache_draft_plan
                    if self.draft_worker is not None
                    else None
                ),
            )
        device_module = torch.get_device_module(model_runner.device)
        self.schedule_stream = (
            None
            if use_mlx()
            else device_module.Stream(priority=envs.SGLANG_PLB_STREAM_PRIORITY.get())
        )
        # Match run_batch / _pp_launch_batch so warmup allocations stay reusable.
        forward_stream = (
            model_runner.forward_stream
            if self.enable_overlap or get_parallel().pp_size > 1 or use_mlx()
            else self.schedule_stream
        )
        with device_module.stream(forward_stream):
            prewarm_graph_pool_borrow()
            if self.draft_worker is None:
                model_runner.prewarm_sampling()
            else:
                self.draft_worker.prewarm_sampling()
        if model_runner.token_to_kv_pool.post_capture_active:
            tic = time.perf_counter()
            model_runner.post_capture_resize_kv_pool(
                draft_runners=(
                    self.draft_worker._draft_model_runners()
                    if self.draft_worker is not None
                    else ()
                )
            )
            self.kv_cache_allocation_time += time.perf_counter() - tic
        kv_cache_builder.agree_on_stage_request_capacity(tp_worker=self.tp_worker)

        if get_model().is_startup_weight_load_overlap:
            self.tp_worker.finalize_startup_weight_load()

        # Adaptive/speculative graphs and post-capture KV sizing can consume
        # the headroom seen by the initial DeepGEMM layout budget. Refresh it
        # after these allocations, before elastic EP rejoins healthy ranks
        # that do not participate in this startup collective.
        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
            refresh_deep_gemm_layout_memory_budget,
        )

        refresh_deep_gemm_layout_memory_budget(model_runner, only_if_initialized=True)

        if (
            get_exec().moe.elastic_ep_backend is not None
            and get_exec().moe.ep_join_mode == "recover"
        ):
            model_runner.post_capture_elastic_ep_recover()

        # Dispatch the model worker
        if self.spec_algorithm.is_none() or self.draft_worker is None:
            # PP+spec: non-last stages have no draft worker; they run the
            # verify-shaped target forward through the plain tp_worker.
            self.model_worker = self.tp_worker
        else:
            self.model_worker = self.draft_worker

        # Get token and memory info from the model worker
        (
            self.max_total_num_tokens,
            self.max_prefill_tokens,
            self.max_running_requests,
            self.max_queued_requests,
            self.max_req_len,
            self.max_req_input_len,
            self.random_seed,
            self.device,
            self.forward_stream,
            _,
            _,
            _,
        ) = self.tp_worker.get_worker_info()
        # DFlash auto-enables the legacy formula; other workloads opt in via
        # --min-free-slots-delay. Built independently of the prefill delayer.
        self.min_free_slots_delayer: Optional[MinFreeSlotsDelayer] = None
        min_free_slots = resolve_min_free_slots(
            get_schedule().min_free_slots_delay,
            self.max_running_requests,
            is_dflash_family=self.spec_algorithm.is_dflash_family(),
        )
        if min_free_slots is not None:
            self.min_free_slots_delayer = MinFreeSlotsDelayer(
                min_free_slots=min_free_slots
            )
        if not get_parallel().pp_max_micro_batch_size:
            get_context().override(
                "scheduler.pp_max_micro_batch_size_default",
                pp_max_micro_batch_size=max(
                    self.max_running_requests // get_parallel().pp_size, 1
                ),
            )

        self.tp_group = get_parallel().tp_group
        self.tp_cpu_group = self.tp_group.cpu_group
        self.attn_tp_group = get_parallel().attn_tp_group
        self.attn_tp_cpu_group = self.attn_tp_group.cpu_group
        self.attn_cp_group = get_parallel().attn_cp_group
        self.attn_cp_cpu_group = self.attn_cp_group.cpu_group
        self.pp_group = get_parallel().pp_group
        self.world_group = get_parallel().world_group

        # NOTE: dp_tp_* are request/data-plane coordination groups (not tensor collectives).
        # Entry rank is the local rank 0 in that group. Use the CPU (gloo) group to
        # broadcast VLM Python objects and avoid CUDA stream/device coupling (#11910).
        self.dp_tp_group = get_dp_tp_group()
        self.dp_tp_cpu_group = self.dp_tp_group.cpu_group

        self.pad_input_ids_func = self.tp_worker.get_pad_input_ids_func()
        set_random_seed(self.random_seed)

        # Print debug info
        self.startup_available_gpu_memory_gb = get_available_gpu_memory(
            self.device, get_device().gpu_id, empty_cache=False
        )
        if get_parallel().tp_rank == 0:
            logger.info(
                f"max_total_num_tokens={self.max_total_num_tokens}, "
                f"chunked_prefill_size={get_schedule().chunked_prefill_size}, "
                f"max_prefill_tokens={self.max_prefill_tokens}, "
                f"max_running_requests={self.max_running_requests}, "
                f"context_len={self.model_config.context_len}, "
                f"{'available_cpu_mem' if self.device == 'cpu' else 'available_gpu_mem'}="
                f"{self.startup_available_gpu_memory_gb:.2f} GB"
            )

    def emit_metrics_constants(self) -> None:
        if not get_observability().enable_metrics:
            return

        self.metrics_collector.emit_constants(
            max_total_num_tokens=self.max_total_num_tokens,
            max_total_num_tokens_window=self.window_token_capacities(),
            max_total_num_tokens_swa=self.swa_tokens_per_layer,
            weight_memory_usage_gb=self.tp_worker.model_runner.weight_load_mem_usage,
            kv_cache_memory_usage_gb=(
                self.token_to_kv_pool_allocator.get_kvcache().mem_usage
            ),
            graph_memory_usage_gb=combine_graph_memory_usage(
                self.tp_worker.graph_memory_usage,
                (
                    None
                    if self.draft_worker is None
                    else self.draft_worker.graph_memory_usage
                ),
            ),
            # TODO: max_running_requests_under_SLO has no setter — dead chain.
            max_running_requests_under_SLO=None,
            page_size=self.page_size,
            num_pages=self.max_total_num_tokens
            // self.token_to_kv_pool_allocator.page_size,
            context_len=self.model_config.context_len,
            startup_available_gpu_memory_gb=self.startup_available_gpu_memory_gb,
        )

    def init_hisparse_coordinator(self) -> None:
        self.hisparse_coordinator: Optional[HiSparseCoordinator] = None
        if not self.enable_hisparse:
            return

        # Coordinator was created inside ModelRunner.initialize() before CUDA graph capture.
        self.hisparse_coordinator = self.tp_worker.model_runner.hisparse_coordinator
        self.hisparse_coordinator.set_decode_producer_stream(self.forward_stream)

    def init_running_status(self):
        self.tp_size = get_parallel().tp_size
        # Set by a runtime PD role switch to break out of the current event loop.
        self._event_loop_should_restart = False
        # Guards against concurrent/re-entrant PD role switches.
        self._pd_role_switch_in_progress = False
        # Set if a role switch tore down the old role but failed to rebuild
        # either the new or the old role; the instance can no longer serve.
        self._pd_role_switch_unhealthy = False
        # Set by the ShutdownReq handler to break the event loop for graceful shutdown.
        self.gracefully_exit = False
        self.waiting_queue = IndexedReqList(ListKind.WAITING, abort=self._abort_waiting)
        # Read on every prefill pass, so cache it.
        self.log_schedule_decisions = get_observability().log_schedule_decisions
        # The running decoding batch for continuous batching
        self.running_batch: ScheduleBatch = ScheduleBatch(reqs=[], batch_is_full=False)
        # Requests merged into a running batch, until they finish or a retract,
        # preemption or pause takes them out.
        self.running_reqs = KeyedReqList(ListKind.DECODING)
        # Prefill requests whose last chunk is in a built batch, until their next
        # holder takes them: the running batch at the merge, the PD transfer
        # queue, HiSparse staging, or a requeue.
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        # The current forward batch
        self.cur_batch_for_debug: Optional[ScheduleBatch] = None
        # The last forward batch
        self.last_batch: Optional[ScheduleBatch] = None
        self.result_queue: deque[
            tuple[ScheduleBatch, GenerationBatchResult | EmbeddingBatchResult]
        ] = deque()
        self.enable_continuous_input_polling = False
        self.enable_skip_finishing_decode = False
        self.forward_ct = 0
        self.return_health_check_ipcs: Deque[Optional[str]] = deque()
        self.flush_wrapper = SchedulerFlushWrapper(
            flush_cache=self.flush_cache,
            is_fully_idle=self.is_fully_idle,
            send_output=self.send_control_output,
        )
        self._last_logged_elastic_radix_namespace: Optional[str] = None
        self.session_controller = SessionController(self.tree_cache)
        self.forward_sleep_time = None

    def init_pause_state(self):
        self.pause_state = PauseState()

    def init_chunked_prefill(self):
        self.chunked_prefill_size = get_schedule().chunked_prefill_size
        self.prefill_decode_interval = get_schedule().prefill_decode_interval or 0
        self._prefill_decode_interval_remaining = 0
        self.prefill_decode_interval_min_bs = (
            get_schedule().prefill_decode_interval_min_bs
        )
        uses_transformers_backend = (
            get_resolved_model_impl(self.model_config) == ModelImpl.TRANSFORMERS
        )
        if (
            self.chunked_prefill_size is not None
            and self.chunked_prefill_size > 0
            and self.model_config.is_multimodal
            and uses_transformers_backend
        ):
            logger.warning(
                "Chunked prefill is disabled for multimodal models with the "
                "Transformers backend to avoid partial multimodal chunk mismatches."
            )
            self.chunked_prefill_size = None
        elif self.chunked_prefill_size is not None and self.chunked_prefill_size <= 0:
            self.chunked_prefill_size = None
        self.chunked_reqs = IndexedReqList(ListKind.CHUNKED, abort=self._abort_chunked)
        self._pending_chunked_abort_req = None
        self.is_mixed_chunk = (
            self.chunked_prefill_size is not None and get_schedule().enable_mixed_chunk
        )

    def maybe_init_dynamic_chunk_sizer(self) -> None:
        """Profile a PP prefill latency model that sizes chunks per stage."""
        self.dynamic_chunk_sizer: Optional[DynamicChunkSizer] = None
        if not (get_schedule().enable_dynamic_chunking and get_parallel().pp_size > 1):
            return
        sizer = DynamicChunkSizer(
            model_runner=self.tp_worker.model_runner,
            model_config=self.model_config,
            tree_cache=self.tree_cache,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            spec_algorithm=self.spec_algorithm,
            chunked_prefill_size=self.chunked_prefill_size,
            max_prefill_tokens=self.max_prefill_tokens,
            page_size=self.page_size,
            device=self.device,
        )
        if sizer.profile_and_fit():
            self.dynamic_chunk_sizer = sizer

    def _should_defer_prefill(self, running_batch: ScheduleBatch) -> bool:
        if self._prefill_decode_interval_remaining == 0:
            return False

        # A small running batch admits prefill every round so it can grow;
        # the interval only protects decode once the batch is large enough.
        # With nothing decoding there is no decode to protect, and waiting only
        # idles the GPU between chunks. DP attention keeps the synchronized
        # cadence because peer ranks may still be decoding.
        nothing_decodes = running_batch.is_empty() or running_batch.is_prefill_only
        if running_batch.batch_size() < self.prefill_decode_interval_min_bs or (
            nothing_decodes and not self.require_mlp_sync
        ):
            self._prefill_decode_interval_remaining = 0
            return False

        self._prefill_decode_interval_remaining -= 1
        return True

    def _negotiate_prefill_delayer_while_deferring(self) -> None:
        # A DP peer below prefill_decode_interval_min_bs does not defer and runs
        # the delayer's all-gather; join it with nothing to prefill.
        if (
            not self.require_mlp_sync
            or self.prefill_decode_interval_min_bs == 0
            or self.prefill_delayer is None
        ):
            return
        PrefillDelayerSinglePassExecutor(
            self.prefill_delayer, token_usage=0.0
        ).finalize(actual_prefill_bs=0)

    def _arm_prefill_decode_interval(self, batch: Optional[ScheduleBatch]) -> None:
        if self.prefill_decode_interval == 0 or batch is None:
            return

        # DP attention synchronizes this flag across ranks. This keeps every
        # rank on the same prefill/decode cadence even when only one rank has
        # local prefill work. Non-DP scheduling can use the local mode directly.
        is_extend = (
            batch.is_extend_in_batch
            if self.require_mlp_sync
            else batch.forward_mode.is_extend()
        )
        if is_extend:
            self._prefill_decode_interval_remaining = self.prefill_decode_interval

    # 【干什么】创建指标报告器。
    def init_metrics_reporter(self) -> None:
        # 把调度器和收集器交给它。
        # Override point for deployments that need a specialized reporter.
        self.metrics_reporter = SchedulerMetricsReporter(
            scheduler=self,
            metrics_collector_context=self.metrics_collector_context,
            metrics_collector=self.metrics_collector,
        )

    def init_schedule_policy(self):
        # Init schedule policy and new token estimation
        self.policy = SchedulePolicy(
            self.schedule_policy,
            self.tree_cache,
            self.enable_hierarchical_cache,
            self.enable_priority_scheduling,
            self.schedule_low_priority_values_first,
            shortest_prefill_aging_factor=get_schedule().shortest_prefill_aging_factor,
            bounded_lpm_enabled=self.dllm_config is None,
        )
        self.policy._on_bounded_state_change = lambda active: (
            self.waiting_queue.set_on_leave(
                self.policy.retire_waiting_members if active else None
            )
        )
        self.prefill_delayer: Optional[PrefillDelayer] = None
        self.prefill_bs_tracker = RecentPrefillBatchSizeTracker(
            window_size=envs.SGLANG_PREFILL_DELAYER_MAX_PREFILL_BS_WINDOW_SIZE.get()
        )
        self.max_prefill_bs: int = 0
        if get_schedule().enable_prefill_delayer:
            if get_disagg().disaggregation_mode == "decode":
                logger.info(
                    "Ignoring --enable-prefill-delayer on decode engine "
                    "(no prefill scheduling path; delayer would be a no-op)."
                )
            else:
                self.prefill_delayer = PrefillDelayer(
                    metrics_collector=(
                        self.metrics_collector
                        if self.metrics_reporter.enable_metrics
                        else None
                    ),
                    max_delay_passes=get_schedule().prefill_delayer_max_delay_passes,
                    token_usage_low_watermark=get_schedule().prefill_delayer_token_usage_low_watermark,
                    debug_log_enabled=get_parallel().attn_tp_rank == 0,
                )

        # NOTE: preemption is enabled by default for priority scheduling.
        # TODO(ch-wan): a unified pool admits by pricing demands, and preemption
        # does not yet ask admission itself whether its victims make room; it
        # stays off there until it does.
        self.enable_priority_preemption = (
            self.enable_priority_scheduling
            and not get_schedule().disable_priority_preemption
            and not get_memory().enable_unified_memory
        )

        self.new_token_ratio_tracker = NewTokenRatioTracker.from_config()

    # 【干什么】告诉看门狗：我在等待，但没有卡死。
    def feed_watchdog(self) -> None:
        """Tell the watchdogs the scheduler is alive while it waits on the host
        inside a step (a page move waiting for network transfers)."""
        # 心跳加 1，看门狗看到数字变了就知道没事。
        self.watchdog_heartbeats += 1

    # 【干什么】启动软看门狗：超时只打印调用栈，不会结束程序。
    def init_soft_watchdog(self):
        # 用户设置了超时时间。
        if (x := get_device().soft_watchdog_timeout) is not None:
            # 创建，它在单独的线程里运行。
            self.soft_watchdog = create_scheduler_watchdog(
                self, watchdog_timeout=x, soft=True
            )

    # 【干什么】创建看门狗、显存管理、跳过接收、暂停接收这几个小组件。
    def init_watch_dog_memory_saver_input_blocker(self):
        # 正式的看门狗：太久没有进展就打印调用栈，然后结束整个引擎。
        # 为什么需要：多卡通信卡住时不会报错，没有它就会永远等下去。
        # Start watchdog thread
        self.watchdog = create_scheduler_watchdog(
            self, watchdog_timeout=get_device().watchdog_timeout
        )

        # [略过] 临时让出显存的功能，强化学习会用到。
        # Init memory saver, profiler and metric stats
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=get_exec().features.enable_memory_saver
        )

        # 不必每一步都去收新请求。设置了间隔时才创建，否则是 None。
        # Init recv skipper and input blocker
        self.recv_skipper = SchedulerRecvSkipper.maybe_create()
        # [略过] 训练和推理共用显卡时用，默认是 None。
        self.input_blocker = (
            SchedulerInputBlocker(noop=get_parallel().attn_tp_rank != 0)
            if get_bool_env_var("SGLANG_ENABLE_COLOCATED_BATCH_GEN")
            else None
        )

        configure_gc_logging("Scheduler")

    def init_disaggregation(self):
        self.mm_receiver = None
        self.disagg_prefill_bootstrap_queue = None
        self.disagg_prefill_transfer_queue = IndexedReqList(
            ListKind.PD_SENDING, abort=self._abort_prefill_transfer
        )
        self.disagg_decode_prealloc_queue = None
        self.disagg_decode_transfer_queue = None

        self.disaggregation_mode = DisaggregationMode(get_disagg().disaggregation_mode)
        self.transfer_backend = TransferBackend(
            get_disagg().disaggregation_transfer_backend
        )

        # In rust-server mode the KV bootstrap server is already up before the
        # PrefillBootstrapQueue's KVManager below registers to it (synchronously;
        # a failed registration only retries ~60s then logs, leaving every PD
        # request unroutable): either the rust api listener serves the HTTP
        # registry (maybe_init_rust_server runs before this method), or, for a
        # transfer backend with its own bootstrap server, the main process has
        # started that server (start_disagg_service_for_rust_server). Only the
        # ascend config store, which start_disagg_service would otherwise
        # create, is left to do here.
        if (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and self._hosts_rust_server()
        ):
            maybe_create_ascend_config_store(
                transfer_backend=self.transfer_backend,
            )

        # A DFLASH draft KV ring is sent as its own state, not as draft KV pages.
        # Decode-seeded DSpark owns a private draft ring outside the PD wire.
        draft_kv_ring = None
        draft_token_to_kv_pool = None
        if (
            self.draft_worker is not None
            and get_spec().speculative_dspark_pd_draft_kv_source != "random"
        ):
            if get_spec().speculative_dflash_draft_kv_ring:
                draft_kv_ring = self.draft_worker.draft_kv_ring
            else:
                draft_token_to_kv_pool = self.draft_worker.primary_draft_kv_pool

        if self.spec_algorithm.carries_draft_hidden_states():
            # Derive the rank-uniform PD wire schema from config because only the
            # last prefill PP stage owns a draft runner.
            draft_model_config = ModelConfig.from_server_args(
                self.server_args,
                model_path=get_spec().speculative_draft_model_path,
                model_revision=get_spec().speculative_draft_model_revision,
                is_draft_model=True,
            )
            disagg_hidden_size, disagg_hidden_states_dtype = (
                get_draft_recurrent_hidden_state_spec_from_config(
                    draft_model_config, self.spec_algorithm
                )
            )
        else:
            disagg_hidden_size = 16  # minimal padding size for RDMA
            disagg_hidden_states_dtype = torch.float32

        # The PD metadata wire schema must match on P and D even when only D
        # enables spec decoding; a seedless prefill writes the invalid sentinel.
        output_dsa_topk_indices_dim = get_dsa_seed_metadata_dim(
            self.model_config.hf_config
        )

        if (
            self.disaggregation_mode == DisaggregationMode.DECODE
        ):  # *8 headroom for MiniMax-M3; *2 for other models.
            buffer_multiplier = (
                8 if is_minimax_sparse(self.model_config.hf_config) else 2
            )
            buffer_size = (self.req_to_token_pool.size) * buffer_multiplier
            self.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(
                buffer_size
            )
            self.disagg_metadata_buffers = MetadataBuffers(
                buffer_size,
                hidden_size=disagg_hidden_size,
                hidden_states_dtype=disagg_hidden_states_dtype,
                max_sampling_mask_tokens=self.server_args.sampling_mask_max_tokens,
                custom_mem_pool=self.token_to_kv_pool_allocator.get_kvcache().maybe_get_custom_mem_pool(),
                max_top_logprobs_num=get_disagg().disaggregation_max_top_logprobs_num,
                output_dsa_topk_indices_dim=output_dsa_topk_indices_dim,
                kv_checksum_enabled=get_disagg().disaggregation_enable_kv_checksum,
            )

            # The decode requests polling kv cache
            self.disagg_decode_transfer_queue = DecodeTransferQueue(
                req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
                metadata_buffers=self.disagg_metadata_buffers,
                scheduler=self,
                tree_cache=self.tree_cache,
            )

            # The decode requests pending for pre-allocation
            self.disagg_decode_prealloc_queue = DecodePreallocQueue(
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                draft_token_to_kv_pool=draft_token_to_kv_pool,
                req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
                metadata_buffers=self.disagg_metadata_buffers,
                scheduler=self,
                transfer_queue=self.disagg_decode_transfer_queue,
                tree_cache=self.tree_cache,
                gpu_id=get_device().gpu_id,
                bootstrap_port=get_disagg().disaggregation_bootstrap_port,
                max_total_num_tokens=self.max_total_num_tokens,
                num_reserved_decode_tokens=get_disagg().num_reserved_decode_tokens,
                transfer_backend=self.transfer_backend,
                draft_kv_ring=draft_kv_ring,
            )

        elif self.disaggregation_mode == DisaggregationMode.PREFILL:
            # *2 for the headroom.
            buffer_size = self.max_running_requests * 2
            self.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(
                buffer_size
            )
            self.disagg_metadata_buffers = MetadataBuffers(
                buffer_size,
                hidden_size=disagg_hidden_size,
                hidden_states_dtype=disagg_hidden_states_dtype,
                max_sampling_mask_tokens=self.server_args.sampling_mask_max_tokens,
                custom_mem_pool=self.token_to_kv_pool_allocator.get_kvcache().maybe_get_custom_mem_pool(),
                max_top_logprobs_num=get_disagg().disaggregation_max_top_logprobs_num,
                output_dsa_topk_indices_dim=output_dsa_topk_indices_dim,
                kv_checksum_enabled=get_disagg().disaggregation_enable_kv_checksum,
            )

            self.disagg_prefill_bootstrap_queue = PrefillBootstrapQueue(
                token_to_kv_pool=self.token_to_kv_pool_allocator.get_kvcache(),
                draft_token_to_kv_pool=draft_token_to_kv_pool,
                req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
                metadata_buffers=self.disagg_metadata_buffers,
                gpu_id=get_device().gpu_id,
                bootstrap_port=get_disagg().disaggregation_bootstrap_port,
                max_total_num_tokens=self.max_total_num_tokens,
                scheduler=self,
                scheduler_stage_metrics=self.scheduler_stage_metrics,
                transfer_backend=self.transfer_backend,
                draft_kv_ring=draft_kv_ring,
            )
            self.enable_staging = envs.SGLANG_DISAGG_STAGING_BUFFER.get()

        # Init mm receiver for EPD disaggregation mode
        if get_disagg().language_only and get_disagg().encoder_transfer_backend in [
            "zmq_to_scheduler",
            "mooncake",
        ]:
            self.mm_receiver = create_mm_receiver(
                self.server_args,
                dtype=self.model_config.dtype,
                hf_config=self.model_config.hf_config,
                scheduler=self,
            )

    def _gpu_work_on_forward_stream(self) -> bool:
        # Muse Spark's monokernel launches need every one of their workgroups resident
        # at once (they wait on each other); a kernel on another stream that takes a CU
        # while one is dispatched can leave it waiting forever. Keep the scheduler's GPU
        # work and the result readback on the forward stream (the host side still
        # overlaps; its kernels queue behind the forward's).
        architectures = self.model_config.hf_config.architectures
        return bool(
            _is_hip
            and get_exec().kernel.enable_amd_monokernel
            and architectures
            and is_muse_spark_architecture(architectures[0])
        )

    def init_overlap(self):
        self.device_module = torch.get_device_module(self.device)

        # FutureMap is always-on: input_ids relay used in both modes.
        # Workers without the spec_v2_attn_backends override fall back to
        # target-only so the helper still produces a safe decision (no
        # accidental opt-out for unaudited shapes).
        if self.draft_worker is not None:
            attn_backends = getattr(
                self.draft_worker,
                "spec_v2_attn_backends",
                (self.tp_worker.model_runner.attn_backend,),
            )
        else:
            attn_backends = (self.tp_worker.model_runner.attn_backend,)
        needs_cpu_seq_lens = decide_needs_cpu_seq_lens(attn_backends)
        needs_confidence_relay = decide_needs_confidence_relay()
        self.future_map = self.spec_algorithm.create_future_map(
            self.device,
            self.req_to_token_pool,
            needs_cpu_seq_lens=needs_cpu_seq_lens,
            needs_confidence_relay=needs_confidence_relay,
        )

        self._confidence_budget_prepare = None
        if (
            needs_confidence_relay
            and self.enable_overlap
            and self.draft_worker is not None
        ):
            self._confidence_budget_prepare = (
                self.draft_worker.get_confidence_budget_prepare()
            )

        # If enable async D2H copy when overlap is enabled
        # Currently used by NVIDIA Confidential Computing (CC) only
        self.enable_async_d2h_copy = False
        self.async_d2h_worker = None

        if use_mlx():
            # MLX uses its own overlap loop and does not create CUDA streams,
            # but the normal non-overlap scheduler path still relays decode
            # input IDs through FutureMap.
            self.result_queue: Deque = deque()
            return

        # forward_stream_ctx / copy_stream are also used by PP (non-overlap)
        # via scheduler_pp_mixin; init unconditionally to match main.
        self.forward_stream_ctx: CudaStreamContext = self.device_module.stream(
            self.forward_stream
        )
        self.copy_stream: CudaStream = (
            self.forward_stream
            if self._gpu_work_on_forward_stream()
            else self.device_module.Stream(
                priority=envs.SGLANG_PLB_STREAM_PRIORITY.get()
            )
        )
        self.copy_stream_ctx: CudaStreamContext = self.device_module.stream(
            self.copy_stream
        )

        if not self.enable_overlap:
            return

        # Under NVIDIA Confidential Computing (CC) the per-step D2H result readback is
        # forced synchronous and blocks the scheduler thread at issue, serializing the
        # overlap pipeline. Offload it to a worker thread (AsyncD2HCopyWorker).
        self.enable_async_d2h_copy = is_confidential_compute()
        if self.enable_async_d2h_copy:
            from sglang.srt.managers.async_d2h_copy_worker import AsyncD2HCopyWorker

            self.async_d2h_worker = AsyncD2HCopyWorker(self.device_module)
            logger.info(
                "NVIDIA Confidential Computing (CC) detected: "
                "using async D2H copy worker to preserve overlap scheduling."
            )

        self.batch_record_buf = [None] * 2
        self.batch_record_ct = 0

    def maybe_init_ngram_embedding(self):
        self.ngram_embedding_manager = (
            self.tp_worker.model_runner.ngram_embedding_manager
        )
        self.use_ngram_embedding = self.tp_worker.model_config.use_ngram_embedding

    def init_deterministic_inference_config(self):
        """Initialize deterministic inference configuration for different attention backends."""
        if not get_exec().deterministic.enable_deterministic_inference:
            self.truncation_align_size = None
            return

        # Only flashinfer needs chunks on its prefill split tiles; triton tiles
        # keys at absolute positions (align_window_kv_to_tiles).
        backend_sizes = {
            "flashinfer": ("SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE", 4096),
        }
        prefill_backend, _ = attention_backends()
        env_var, default_size = backend_sizes.get(prefill_backend, (None, None))
        self.truncation_align_size = (
            get_int_env_var(env_var, default_size) if env_var else None
        )

    def init_dsa_kpool_truncation_align(self):
        """Kpool compress-write asserts chunked extends start on pool boundaries.
        Use the LCM to preserve any existing deterministic-inference alignment."""
        from sglang.srt.configs.model_config import (
            get_dsa_index_kpool,
            is_deepseek_dsa,
        )

        if not is_deepseek_dsa(self.model_config.hf_config):
            return

        dsa_index_kpool = get_dsa_index_kpool(self.model_config.hf_config)
        if dsa_index_kpool <= 1:
            return

        if self.truncation_align_size is None:
            self.truncation_align_size = dsa_index_kpool
        else:
            self.truncation_align_size = math.lcm(
                self.truncation_align_size, dsa_index_kpool
            )

    def init_mamba_truncation_align(self):
        """Under DCP a mamba checkpoint may only be donated where the cached
        prefix sits on the kernel chunk grid, so a chunk that stops anywhere
        else costs the request every donation it would have made after that.
        Without DCP the prefix-relative rule already donates, so leave the
        existing alignment alone, except where unified memory retires window
        rows behind the checkpoints (`mamba_prefill_chunk_grid`): there every
        cut lands on the checkpoint grid. Use the LCM to preserve any alignment
        that is already set."""
        chunk_size = mamba_prefill_chunk_grid(getattr(self, "tree_cache", None))
        if chunk_size <= 1:
            return

        if self.truncation_align_size is None:
            self.truncation_align_size = chunk_size
        else:
            self.truncation_align_size = math.lcm(
                self.truncation_align_size, chunk_size
            )

    def check_truncation_align_fits_chunk(self):
        """A chunk shorter than the alignment truncates to zero tokens, so a prompt
        longer than the chunk would wait in the queue forever."""
        align = self.truncation_align_size
        chunk = self.chunked_prefill_size
        if align is None or chunk is None or chunk >= align:
            return
        if self.disaggregation_mode == DisaggregationMode.DECODE:
            # A decode server never prefills a prompt.
            return
        attn_dp_size = get_parallel().attn_dp_size
        dp_note = (
            f" (--chunked-prefill-size is split across {attn_dp_size} DP attention ranks)"
            if attn_dp_size > 1
            else ""
        )
        raise ValueError(
            f"Chunked prefill is aligned to {align} tokens, but each rank's "
            f"chunked prefill size is {chunk}{dp_note}; a prompt longer than "
            f"{chunk} tokens could never be scheduled. Raise --chunked-prefill-size "
            f"to at least {align * attn_dp_size}. The alignment includes the Mamba "
            f"state checkpoint grid under DCP, and under --enable-unified-memory "
            f"when sliding-window layers retire their rows behind the cached "
            f"checkpoints; with the flashinfer backend under deterministic "
            f"inference, lowering SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE also "
            f"helps."
        )

    # 【干什么】建立"消息类型 → 处理函数"的对照表。
    # 【何时被调用】启动时建立一次；process_input_requests 每收到一条消息就查一次。
    # [图] recv_req ─▶ 看它是什么类型 ─▶ 调用右边的函数
    # 怎么读：先看前两行（生成请求、向量请求）和 AbortReq，其余都是控制命令。
    def init_request_dispatcher(self):
        # 列表里每一项是（消息类型，处理函数）。
        self._request_dispatcher = TypeBasedDispatcher(
            [
                # 生成请求。最常用。
                (TokenizedGenerateReqInput, self.handle_generate_request),
                # 向量请求。
                (TokenizedEmbeddingReqInput, self.handle_embedding_request),
                # 一批生成请求。
                (BatchTokenizedGenerateReqInput, self.handle_batch_generate_request),
                # 一批向量请求。
                (BatchTokenizedEmbeddingReqInput, self.handle_batch_embedding_request),
                # 清空前缀缓存。
                (FlushCacheReqInput, self.flush_wrapper.handle),
                # [略过] 清空多级缓存。
                (ClearHiCacheReqInput, self.clear_hicache_storage_wrapped),
                # [略过] 接上外部存储。
                (AttachHiCacheStorageReqInput, self.attach_hicache_storage_wrapped),
                # [略过] 断开外部存储。
                (DetachHiCacheStorageReqInput, self.detach_hicache_storage_wrapped),
                # 取消请求。阶段 8 细讲。
                (AbortReq, self.abort_request),
                # 打开会话。
                (OpenSessionReqInput, self.open_session),
                # 关闭会话。
                (CloseSessionReqInput, self.close_session),
                # [略过] 释放 OCR 文档。
                (ReleaseUocrDocReqInput, self.release_uocr_doc),
                # 从磁盘更新权重。往下一组都和更新权重有关，由 weight_updater 处理。
                (
                    UpdateWeightFromDiskReqInput,
                    self.weight_updater.update_weights_from_disk,
                ),
                # 建立接收权重的通信组。
                (
                    InitWeightsUpdateGroupReqInput,
                    self.weight_updater.init_weights_update_group,
                ),
                # 销毁通信组。
                (
                    DestroyWeightsUpdateGroupReqInput,
                    self.weight_updater.destroy_weights_update_group,
                ),
                # [略过] 建立发送权重的通信组。
                (
                    InitWeightsSendGroupForRemoteInstanceReqInput,
                    self.init_weights_send_group_for_remote_instance,
                ),
                # [略过] 把权重发给另一个实例。
                (
                    SendWeightsToRemoteInstanceReqInput,
                    self.send_weights_to_remote_instance,
                ),
                # 开始更新权重。
                (
                    BeginWeightUpdateReqInput,
                    self.weight_updater.begin_weight_update,
                ),
                # 结束更新权重。
                (
                    EndWeightUpdateReqInput,
                    self.weight_updater.end_weight_update,
                ),
                # [略过] 硬件平台自己的方式。
                (
                    PluginWeightUpdateReqInput,
                    self.weight_updater.plugin_weight_update,
                ),
                # 从训练进程的显卡接收权重。
                (
                    UpdateWeightsFromDistributedReqInput,
                    self.weight_updater.update_weights_from_distributed,
                ),
                # 直接给张量。
                (
                    UpdateWeightsFromTensorReqInput,
                    self.weight_updater.update_weights_from_tensor,
                ),
                # [略过] 从 checkpoint-engine 接收。
                (
                    UpdateWeightsFromIPCReqInput,
                    self.weight_updater.update_weights_from_ipc,
                ),
                # 只改版本号。
                (
                    UpdateWeightVersionReqInput,
                    self.handle_update_weight_version,
                ),
                # 按名字读取权重。
                (
                    GetWeightsByNameReqInput,
                    self.weight_updater.get_weights_by_name,
                ),
                # 临时让出显存。
                (
                    ReleaseMemoryOccupationReqInput,
                    self.weight_updater.release_memory_occupation,
                ),
                # 要回显存。
                (
                    ResumeMemoryOccupationReqInput,
                    self.weight_updater.resume_memory_occupation,
                ),
                # 检查权重。
                (
                    CheckWeightsReqInput,
                    self.weight_updater.check_weights,
                ),
                # 测试用：变慢。
                (SlowDownReqInput, self.slow_down),
                # [略过] 切换 PD 角色。
                (PdRoleSwitchReqInput, self.handle_pd_role_switch),
                # 性能分析。lambda 会在调用时才去取 profiler_manager。
                (
                    ProfileReq,
                    lambda req: self.profiler_manager._profile(req),
                ),
                # 减少垃圾回收开销。
                (FreezeGCReq, self.handle_freeze_gc),
                # 退出。
                (ShutdownReq, self.handle_shutdown),
                # 查询内部状态。
                (GetInternalStateReq, self.get_internal_state),
                # 修改内部状态。
                (SetInternalStateReq, self.set_internal_state),
                # [略过] 查询多级缓存的布局。
                (GetHiCacheL3LayoutReq, self.get_hicache_l3_cache_layout),
                # 执行指定的方法。
                (RpcReqInput, self.handle_rpc_request),
                # [略过] 记录 MoE 专家使用情况。
                (ExpertDistributionReq, self.expert_distribution_handle),
                # 从磁盘加载 LoRA。
                (LoadLoRAAdapterReqInput, self.load_lora_adapter),
                # 用张量加载 LoRA。
                (
                    LoadLoRAAdapterFromTensorsReqInput,
                    self.load_lora_adapter_from_tensors,
                ),
                # 卸载 LoRA。
                (UnloadLoRAAdapterReqInput, self.unload_lora_adapter),
                # 暂停生成。
                (PauseGenerationReqInput, self.pause_generation),
                # 恢复生成。
                (ContinueGenerationReqInput, self.continue_generation),
                # 修改日志设置。
                (ConfigureLoggingReq, self.configure_logging),
                # [略过] 弹性扩容。
                (ScaleElasticEPReqInput, self.handle_scale_elastic_ep),
                # [略过] 张量导出工具。
                (DumperControlReqInput, self.handle_dumper_control),
                # [略过] 添加外部语料。
                (AddExternalCorpusReqInput, self.add_external_corpus),
                # [略过] 删除外部语料。
                (
                    RemoveExternalCorpusReqInput,
                    self.remove_external_corpus,
                ),
                # [略过] 列出外部语料。
                (
                    ListExternalCorporaReqInput,
                    self.list_external_corpora,
                ),
            ]
        )

    # 【干什么】准备启动信息，通过管道告诉主进程"我准备好了"。
    def get_init_info(self) -> Dict[str, Any]:
        """Return scheduler initialization info for handshake.

        This method provides the initialization info needed by the tokenizer manager
        and other components to verify the scheduler is ready.
        """
        # 组装成字典：状态、KV 缓存容量、输入长度上限、启动耗时。
        result_dict = {
            "status": "ready",
            "max_total_num_tokens": self.max_total_num_tokens,
            "max_req_input_len": self.max_req_input_len,
            "startup_time": self.startup_time,
        }

        # [略过] 有内嵌的 Rust 服务。
        if self.rust_server is not None:
            # [略过] 告诉主进程它在哪个进程里。
            # The main process waits for this process's crash dump.
            result_dict["rust_server_pid"] = os.getpid()
        # [略过] 多级缓存的布局。
        result_dict["hicache_object_layout"] = self._hicache_l3_layout()

        # [略过] 开了 gRPC。
        if get_serving().grpc_port is not None:
            # [略过] 缓存通知的地址。
            result_dict["kv_event_sources"] = (
                self.kv_events_publisher.local_kv_event_sources(
                    self.page_size * get_parallel().dcp_size
                )
            )
        # 返回。
        return result_dict

    # 【干什么】退出前释放资源。
    # 【何时被调用】run_scheduler_process 的 finally 里，正常退出时。
    def release_host_resources(self) -> None:
        # 关闭接收请求的组件。
        self.request_receiver.close()
        # [略过] 长文档 OCR。
        if self.uocr_runtime is not None:
            # [略过] 关闭。
            self.uocr_runtime.close()
        # [略过] HiSparse。
        # Release pinned host buffers in userspace on graceful shutdown; see
        # HostKVCache.destroy. Called from run_scheduler_process's finally.
        if self.hisparse_coordinator is not None:
            # [略过] 销毁。
            self.hisparse_coordinator.destroy()
        # 释放前缀缓存占用的内存，例如多级缓存申请的大块内存。
        self.tree_cache.release_host_resources()
        # [略过] decode 端的 KV 搬运组件。
        if self.decode_offload_manager is not None:
            # [略过] 释放它的内存。
            self.decode_offload_manager.release_host_resources()
        # [略过] 释放记录 MoE 专家选择的对象。
        destroy_global_experts_capturer()
        # [略过] 释放记录稀疏注意力选择的对象。
        destroy_global_indexer_capturer()

        # [略过] 关闭一致性检查。
        rank_consensus_checker.shutdown()

    # 【干什么】做最后的准备，然后进入调度循环，不再返回。
    # 【何时被调用】run_scheduler_process 里，向父进程汇报"就绪"之后。
    def run_event_loop(self) -> None:
        """Run the scheduler's event loop.

        The event loop blocks until shutdown.
        """
        # [略过] 监视 Triton 编译的内核：之后若有内核在服务期间才加载，会打出日志。
        # Engine init (graph capture, warmups) is done; from here on any
        # Triton kernel device-load is a lazy first-use at serving time.
        triton_load_watch.install()
        # 标记"从现在起正式服务"，之前的加载属于正常启动。
        triton_load_watch.mark_serving_started()

        # [略过] 苹果芯片的 MLX 后端走单独的路。
        if use_mlx():
            # 开始统计调度器的时间花在哪里。
            # MLX overlap uses mx.async_eval for CPU/GPU overlap,
            # not PyTorch MPS streams.
            self.metrics_reporter.start_scheduler_time_accounting()
            # 进入循环。
            dispatch_event_loop(self)
            # 循环退出后直接结束。
            return

        # CPU 上运行时没有"流"的概念。
        if self.device == "cpu":
            # 把同步函数换成什么也不做的空函数。
            self.schedule_stream.synchronize = lambda: None  # No-op for CPU
        # NVIDIA 或 AMD 显卡，并且，
        elif (is_cuda() or _is_hip) and (
            # 开启了重叠调度，或者用了流水线并行。
            # 这两种情况都要求"调度"和"前向"用不同的 CUDA 流，才能同时进行。
            self.enable_overlap or get_parallel().pp_size > 1
        ):
            # [略过] 个别 AMD 模型要求两者用同一条流。
            # CUDA/HIP streams come from a fixed round-robin pool. Redraw if this
            # stream aliases forward_stream, which would eliminate scheduler
            # overlap. Only CUDA/HIP streams expose a ``cuda_stream`` handle;
            # other accelerators (e.g. NPU/XPU) skip the alias check.
            if self._gpu_work_on_forward_stream():
                # 于是直接共用前向的流。
                self.schedule_stream = self.forward_stream
            # CUDA 的流来自固定的池子，新建的流可能碰巧就是前向用的那一条。
            elif self.schedule_stream.cuda_stream == self.forward_stream.cuda_stream:
                # 碰巧相同就重新挑一条，否则两边会互相排队，重叠调度就失效了。
                self.schedule_stream = allocate_distinct_stream(
                    # 挑一条与 forward_stream 不同的。
                    self.device_module, (self.forward_stream,)
                )
        # 是否启用"先读后写"保护：上一次前向还没读完共享缓冲区时，
        # 调度器不能覆盖它。
        # The global WAR barrier fences the scheduler's next shared-buffer write
        # on the previous forward's read of the unified memory pool.
        self._war_barrier_enabled = is_war_barrier_enabled()
        # 之后调度器自己的 GPU 操作都放在 schedule_stream 上。
        with self.device_module.StreamContext(self.schedule_stream):
            # 开始统计调度器的时间花在哪里。
            self.metrics_reporter.start_scheduler_time_accounting()
            # 进入调度循环，直到服务关闭才返回。
            dispatch_event_loop(self)

    def _apply_war_barrier(self):
        # WAR: keep later schedule_stream writes behind this forward's shared reads.
        # Clearing matters: a phase that skips the publish then falls back to coarse.
        if not self._war_barrier_enabled:
            return
        runner = self.model_worker.last_shared_read_runner
        ev = runner.shared_read_done_event
        runner.shared_read_done_event = None
        if ev is not None and not envs.SGLANG_FORCE_COARSE_WAR_BARRIER.get():
            self.schedule_stream.wait_event(ev)
        else:
            self.schedule_stream.wait_stream(self.forward_stream)

    def wait_for_launched_forward(self) -> None:
        """Order later schedule_stream work after every launched forward, not only
        after its shared reads; an in_place pause can leave one reading the weights."""
        if self.enable_overlap or get_parallel().pp_size > 1:
            self.schedule_stream.wait_stream(self.forward_stream)

    # 【干什么】统计事件循环执行了多少次。
    def increment_scheduler_iterations(self) -> None:
        # 开了指标。
        if get_observability().enable_metrics:
            # 次数加 1。
            self.metrics_collector.increment_scheduler_iterations()

    @DynamicGradMode()
    def event_loop_normal(self):
        """A normal scheduler loop."""
        while True:
            if self.gracefully_exit:
                break
            self.increment_scheduler_iterations()

            # Receive requests
            self.ingest_requests()
            if self.pause_state.paused:
                self._record_scheduler_state_for_paused_engine()
                continue

            # Get the next batch to run
            plan = self.get_next_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            self.cur_batch_for_debug = batch

            # Launch the current batch
            if batch:
                result = self.run_batch(batch)
                self.process_batch_result(batch, result)
            else:
                # When the server is idle, do self-check and re-init some states.
                self._sched_idled = True
                self.on_idle()

            # Update last_batch
            self.last_batch = batch
            self.invariant_checker.run(CheckPhase.BUSY, batch)

    @DynamicGradMode()
    def event_loop_overlap(self):
        """A scheduler loop that overlaps the CPU processing and GPU computation."""
        self.enable_skip_finishing_decode = True
        self.result_queue: Deque[
            Tuple[ScheduleBatch, Union[GenerationBatchResult, EmbeddingBatchResult]]
        ] = deque()

        def pop_and_process():
            # Process the results of the last batch
            tmp_batch, tmp_result = self.result_queue.popleft()
            self.process_batch_result(tmp_batch, tmp_result)

        while True:
            if self.gracefully_exit:
                break
            self.increment_scheduler_iterations()

            # Receive requests
            self.ingest_requests()
            if self.pause_state.paused:
                self._record_scheduler_state_for_paused_engine()
                continue

            process_last_batch_early = self.should_process_last_batch_early(
                self.last_batch
            )
            if process_last_batch_early:
                pop_and_process()
                # Opportunistic flush at the early-processing sync boundary:
                # forward_stream is idle (prev forward drained, next not launched),
                # so `_flush`'s non-urgent guard compacts freely. Sync-free. A
                # failure propagates: a move that stopped midway leaves the pool's
                # page tables and ledger inconsistent.
                if self.enable_unified_memory:
                    self.token_to_kv_pool_allocator.flush_opportunistic()

            # Get the next batch to run
            plan = self.get_next_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            self.cur_batch_for_debug = batch

            # Launch the current batch
            if batch:
                batch_result = self.run_batch(batch)
                # Fence result processing behind this forward's shared reads.
                self._apply_war_barrier()
                self.result_queue.append((batch.copy(), batch_result))
            else:
                batch_result = None
                self._sched_idled = True

            # Process the last batch
            if self.last_batch:
                if not process_last_batch_early:
                    pop_and_process()
            elif batch is None:
                # When the server is idle, do self-check and re-init some states
                self.on_idle()

            # Run sample of the current batch
            # It depends on the result of the last batch (e.g., grammar), so we run it after the last batch is processed.
            if self.is_generation:
                self.launch_batch_sample_if_needed(batch_result, batch)

            # Update last_batch
            self.last_batch = batch

            self.invariant_checker.run(CheckPhase.BUSY, batch)

    def should_process_last_batch_early(
        self, last_batch: Optional[ScheduleBatch]
    ) -> bool:
        """Whether to process the last result before scheduling the next batch,
        not after launching it, so the requests it finishes are never launched."""
        if last_batch is None:
            return False

        # A prefill's result goes early, for its TTFT. Under DP, is_extend_in_batch is
        # synced, so all ranks decide the same (no deadlock).
        if envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.get():
            if self.require_mlp_sync:
                last_batch_is_extend = last_batch.is_extend_in_batch
            else:
                last_batch_is_extend = last_batch.forward_mode.is_extend()
            if last_batch_is_extend:
                return True

        # The next batch's grammar bitmask needs this result's FSM advance.
        return last_batch.grammar_needs_sync()

    def _advance_pending_grammar(self):
        """Grammar barrier (spec-v2 overlap): advance the FSM over any not-yet
        -processed decode result still in the queue, so a following verify()'s
        bitmask sees the previous batch's committed tokens. Invoked mid-worker
        (before generate_token_bitmask) so the CPU advance overlaps the target
        verify forward. Idempotent; no-op when the queue is empty or has no grammar.
        """
        for prev_batch, prev_result in self.result_queue:
            self.batch_result_processor.advance_grammar_fsm(prev_result, prev_batch)

    def ingest_requests(self, stop_at_pause: bool = False) -> List:
        """Receive and broadcast input, then dispatch queued requests in order.

        With stop_at_pause, retain the first pause and all following inputs
        until the caller reaches a scheduling boundary. Receiving and broadcasting
        continue each pass; all ranks retain the same suffix.

        The one place a new per-iteration input source belongs; the return
        value, held requests included, exists for the pipeline stages that
        relay requests onward.
        """
        if self.uocr_runtime is not None:
            # Document windows released while their predecessor's KV was freed.
            released = self.uocr_runtime.released
            for req in list(released):
                self._add_request_to_queue(req)
        local_reqs = []
        # Avoid re-enqueuing timeout aborts while dispatch is stopped at a pause.
        if (
            not self.pause_state.holds_inputs()
            and get_parallel().pp_rank == 0
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        ):
            local_reqs = self._poll_timeout_aborts()
        recv_start_ns = time.monotonic_ns()
        received_reqs = self.request_receiver.recv_requests(local_reqs=local_reqs)
        recv_reqs = self.pause_state.take_inputs(
            received_reqs, stop_at_pause=stop_at_pause
        )

        if recv_reqs:
            # Count successful receive/broadcast time as active; empty polls stay idle.
            self.metrics_reporter.record_scheduler_active(recv_start_ns)
        self.process_input_requests(recv_reqs)
        return received_reqs

    # 【干什么】逐条处理这一步收到的消息。
    # 【何时被调用】事件循环每一步的开头，在 recv_requests 之后。
    # [图] recv_reqs ─▶ 逐条：是健康检查且正忙？─ 是 ─▶ 记下来，稍后回复
    #                               │ 否
    #                               ▼
    #                     _request_dispatcher 查表，执行处理函数
    #                               │
    #                  有返回值？── 是 ─▶ 发回给发起者
    #                               └ 否 ─▶ 结束（普通请求已进入等待队列）
    # [并发] 所有 rank 收到的消息完全一样，处理顺序也一样，所以状态能保持一致。
    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_REQUESTS)
    def process_input_requests(self, recv_reqs: List):
        # 当前时间。
        now = time.monotonic()
        # 关闭太久没有使用的会话。
        self.session_controller.maybe_reap(now)

        # 逐条处理。
        for recv_req in recv_reqs:
            # [略过] 取出里面分好词的请求。
            # Before any early exit, so every request releases its CUDA IPC pool slot.
            for tokenized_req in self._tokenized_requests(recv_req):
                # [略过] 带了替换用的向量。
                if tokenized_req.positional_embed_overrides is not None:
                    # [略过] 把向量放到本进程的显卡上。
                    tokenized_req.positional_embed_overrides.reconstruct(
                        get_device().gpu_id
                    )

            # [略过] 图片特征的读取错误，默认没有。
            vmm_errors = None
            # [略过] 用共享显存传图片特征。
            if get_mm().mm_feature_transport == "cuda_vmm":
                # [略过] 把特征读进来，并收集错误。
                vmm_errors = self._materialize_cuda_vmm_inputs(recv_req)

            # 收到健康检查，但现在有请求正在执行。
            # 说明调度器活着，不必真的再跑一次。
            # Skip health check when server is busy — ongoing requests already carry health info.
            if is_health_check_generate_req(recv_req) and not self.is_fully_idle(
                for_health_check=True
            ):
                # 记下要回复谁，稍后由 maybe_send_health_check_signal 回复。
                self.return_health_check_ipcs.append(
                    getattr(recv_req, "http_worker_ipc", None)
                )
                # 处理下一条。
                continue

            # [略过] 有图片特征读取失败。
            if vmm_errors is not None and any(vmm_errors):
                # [略过] 成功的照常处理，失败的返回错误。
                self._dispatch_tokenized_mm_requests(recv_req, vmm_errors)
                # [略过] 处理下一条。
                continue

            # 按消息类型查表，并执行对应的函数。普通请求会进入等待队列，返回 None。
            output = self._request_dispatcher(recv_req)
            # 没有返回值。
            if output is None:
                # [略过] Rust 服务模式下，有些命令需要回复"收到了"。
                output = self._rust_control_ack(recv_req)
            # 有返回值，要发回去。
            if output is not None:
                # 是 collective_rpc 的回复。
                if self.rust_server is None and isinstance(output, RpcReqOutput):
                    # 只有带头的 rank 才有这个连接。
                    if self.ipc_channels.recv_from_rpc is not None:
                        # 直接发回 Engine。
                        sock_send(self.ipc_channels.recv_from_rpc, output)
                # [略过] 流水线并行时的"让出显存"。
                elif get_parallel().pp_size > 1 and isinstance(
                    output, ReleaseMemoryOccupationReqOutput
                ):
                    # [略过] 要等每一段都完成才能回复。
                    # Answered by the first stage once every stage has released.
                    self._pp_pass_release_verdict(output, recv_req)
                # 其他控制命令。
                else:
                    # 发回 TokenizerManager。
                    self.send_control_output(output, recv_req)

        # 之前有"清空缓存"的命令，因为忙没能执行，这里再试一次。
        self.flush_wrapper.check_pending()
        # [略过] 有外部语料。
        if self.external_corpus_manager is not None:
            # [略过] 看看是否加载完了。
            self.external_corpus_manager.check_pending_load()

        # [略过] PD 分离：角色已经切换。
        # A runtime PD role switch rebuilt the disaggregation structures for a new
        # role. The response has already been sent above; now break out of the
        # current (old-role) event loop so the supervisor can re-dispatch.
        if get_disagg().enable_pd_role_switch and self._event_loop_should_restart:
            # [略过] 清掉标记。
            self._event_loop_should_restart = False
            # [略过] 用异常跳出当前循环，由外层按新角色重新开始。
            raise role_switch.PdRoleSwitchRestart()

    # 【干什么】通知主进程"这条请求被取消了"。
    # 用在不经过普通结果通道的请求上，例如还在排队就被取消。
    def send_abort_output(self, abort_req: AbortReq, req: Req) -> None:
        """Report a request the scheduler ends outside the output stream
        (aborted while queued, preempted, retracted or rejected)."""
        # [略过] 调试用的记录。
        record_send(req, "abort")
        # [略过] 内嵌的 Rust 服务。
        if self.rust_server is not None:
            # [略过] 直接交给它。
            # The zmq tokenizer socket is not consumed in Rust mode.
            self.rust_server.push_abort(abort_req, req)
        # 默认走这里。
        else:
            # 让 detokenizer 忘掉这条请求。
            self.output_streamer.release_detokenize_state(req)
            # 直接发给主进程，不经过 detokenizer。
            self.ipc_channels.send_to_tokenizer.send_output(abort_req, req)

    # The control requests whose handlers return nothing: Python's
    # TokenizerManager fire-and-forgets them. The Rust frontend waits for one
    # reply per control request, so under it each gets a ControlAckOutput.
    _RUST_ACKED_CONTROL_REQUESTS = (
        PauseGenerationReqInput,
        ContinueGenerationReqInput,
        FreezeGCReq,
        ConfigureLoggingReq,
        CloseSessionReqInput,
    )

    # [略过] 【干什么】Rust 服务模式：给没有返回值的命令补一个"收到了"。
    def _rust_control_ack(self, recv_req):
        """The reply the Rust frontend waits for after a no-reply control
        handler ran; None for any other request, and under the Python frontend."""
        # [略过] 不是需要补回复的命令。
        if not isinstance(recv_req, self._RUST_ACKED_CONTROL_REQUESTS):
            # [略过] 不用补。
            return None
        # [略过] 只有 Rust 模式才补。
        return ControlAckOutput() if self.rust_server is not None else None

    # 【干什么】把控制命令的结果发回去。
    def send_control_output(self, output, recv_req) -> None:
        """Answer a control request, at dispatch or later (a deferred flush)."""
        # [略过] 内嵌的 Rust 服务。
        if self.rust_server is not None:
            # [略过] 直接交给它。
            # Embedded Rust server: every control-request response goes
            # back through the egress ring (the zmq tokenizer socket is
            # not consumed); the Rust api_server shapes it per-endpoint.
            self.rust_server.push_control_output(recv_req, output)
        # 默认走这里。
        else:
            # 发给主进程。传入 recv_req 是为了知道该回复哪个 tokenizer 进程。
            self.ipc_channels.send_to_tokenizer.send_output(output, recv_req)

    # 【干什么】不管是单条还是一批，都统一成元组返回，方便循环处理。
    @staticmethod
    def _tokenized_requests(recv_req):
        # 单条请求。
        if isinstance(
            recv_req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)
        ):
            # 变成只有一项的元组。
            return (recv_req,)
        # 一批请求。
        if isinstance(
            recv_req,
            (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput),
        ):
            # 变成元组。
            return tuple(recv_req)
        # 控制命令，里面没有请求。
        return ()

    def _gather_vmm_materialization_errors(
        self, local_error: Optional[str]
    ) -> List[Optional[str]]:
        if not (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and self.dp_tp_cpu_group is not None
        ):
            return [local_error]

        world_size = torch.distributed.get_world_size(group=self.dp_tp_cpu_group)
        errors = [None] * world_size
        torch.distributed.all_gather_object(
            errors,
            local_error,
            group=self.dp_tp_cpu_group,
        )
        return errors

    def _materialize_cuda_vmm_inputs(self, recv_req) -> Optional[List[Optional[str]]]:
        """Materialize each request and agree on failures across TP ranks."""
        tokenized_reqs = self._tokenized_requests(recv_req)
        if not tokenized_reqs:
            return None

        request_errors = []
        for tokenized_req in tokenized_reqs:
            # The request broadcast makes this skip consistent across ranks.
            if tokenized_req.mm_inputs is None:
                request_errors.append(None)
                continue

            local_error = None
            try:
                if not isinstance(tokenized_req.mm_inputs, MultimodalInputs):
                    tokenized_req.mm_inputs = self.mm_feature_receive_budget.materialize(
                        tokenized_req.mm_inputs,
                        requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
                    )
            except Exception as error:
                local_error = f"{type(error).__name__}: {error}"

            rank_errors = self._gather_vmm_materialization_errors(local_error)
            failed_ranks = [
                rank for rank, error in enumerate(rank_errors) if error is not None
            ]
            if failed_ranks:
                details = "; ".join(
                    f"rank {rank}: {rank_errors[rank]}" for rank in failed_ranks
                )
                error_msg = f"Multimodal feature reconstruction failed ({details})"
                logger.error(error_msg)
                if isinstance(
                    tokenized_req.mm_inputs,
                    (MultimodalInputs, MultimodalProcessorOutput),
                ):
                    for item in tokenized_req.mm_inputs.mm_items:
                        item.release_transport_proxies()
                tokenized_req.mm_inputs = None
                request_errors.append(error_msg)
            else:
                request_errors.append(None)
        return request_errors

    def _dispatch_tokenized_mm_requests(
        self, recv_req, errors: List[Optional[str]]
    ) -> None:
        tokenized_reqs = self._tokenized_requests(recv_req)
        if len(tokenized_reqs) != len(errors):
            raise RuntimeError("VMM materialization results do not match requests")
        for tokenized_req, error in zip(tokenized_reqs, errors, strict=True):
            if isinstance(tokenized_req, TokenizedGenerateReqInput):
                self.handle_generate_request(tokenized_req, mm_input_error=error)
            elif isinstance(tokenized_req, TokenizedEmbeddingReqInput):
                self.handle_embedding_request(tokenized_req, mm_input_error=error)
            else:
                raise TypeError(
                    f"Unsupported tokenized request type: {type(tokenized_req).__name__}"
                )

    def init_profiler(self) -> None:
        self.profiler_manager = SchedulerProfilerManager(
            get_forward_ct=lambda: self.forward_ct,
        )

    def init_weight_updater(self) -> None:
        self.weight_updater = SchedulerWeightUpdaterManager(
            tp_worker=self.tp_worker,
            draft_worker=self.draft_worker,
            memory_saver_adapter=self.memory_saver_adapter,
            flush_cache=self.flush_cache,
            is_fully_idle=self.is_fully_idle,
            scheduler=self,
            metrics_collector=self.metrics_collector,
        )

    def init_lora_drainer(self) -> None:
        if get_lora().lora_drain_wait_threshold > 0.0:
            self.lora_drainer = LoRADrainer(
                get_lora().max_loras_per_batch,
                get_lora().lora_drain_wait_threshold,
            )
        else:
            self.lora_drainer = None

    def init_lora_overlap_loader(self) -> None:
        if self.enable_lora_overlap_loading:
            self.lora_overlap_loader = LoRAOverlapLoader(
                self.tp_worker.model_runner.lora_manager
            )

    def init_grammar_manager(self) -> None:
        self.grammar_manager = GrammarManager(self)

    def maybe_init_mm_feature_receive_budget(self) -> None:
        self.mm_feature_receive_budget = None
        if get_mm().mm_feature_transport == "cuda_vmm":
            self.mm_feature_receive_budget = ReceiveFeatureBudget(
                device_index=torch.cuda.current_device(),
                # Reserved per rank out of the KV budget by mm_runtime_reservation_gb.
                gpu_budget_bytes=envs.SGLANG_MM_FEATURE_CACHE_MB.get() << 20,
            )

    def maybe_init_scripted_scheduler_hook(self) -> None:
        if envs.SGLANG_TEST_SCRIPTED_RUNTIME.get():
            from sglang.test.scripted_runtime.scheduler_hook import (
                ScriptedSchedulerHook,
            )

            self.scripted_scheduler_hook = ScriptedSchedulerHook(
                scheduler=self,
                tokenizer_recv_proxy=self.ipc_channels.recv_from_tokenizer,
            )
        else:
            self.scripted_scheduler_hook = None

    # [略过] 【干什么】本 rank 是否要内嵌 Rust 服务。
    def _hosts_rust_server(self) -> bool:
        """Whether this scheduler rank embeds the Rust server (rank 0 only) —
        and with it the server-process duties a Python ``TokenizerManager``
        would otherwise own (e.g. serving the PD KV bootstrap registry)."""
        # [略过] 开启了，并且本进程是带头的 rank。
        return envs.SGLANG_RUST_SERVER.get() and (
            get_parallel().pp_rank == 0
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        )

    def maybe_init_rust_server(self, port_args: PortArgs) -> None:
        """Start the embedded Rust server (rank 0) if ``SGLANG_RUST_SERVER`` is
        set, and point the ingress receiver at it. All the plumbing lives in
        ``RustServer`` (scheduler_components/rust_scheduler.py)."""

        hosts_listener = self._hosts_rust_server()
        # A collective: every rank takes part so the listener ranks learn
        # every other listener's address, for control-request fan-out.
        self.rust_server_endpoints = (
            self.get_rust_server_class().gather_server_endpoints(hosts_listener)
            if envs.SGLANG_RUST_SERVER.get()
            else []
        )
        # Also a collective: attention-DP listeners sharing one CPU mask split it.
        frontend_cpu_share = (
            self.get_rust_server_class().gather_frontend_cpu_share(hosts_listener)
            if envs.SGLANG_RUST_SERVER.get()
            else (0, 1)
        )
        if not hosts_listener:
            # Always define the attribute: init_output_streamer and the
            # process_input_requests hook read self.rust_server unconditionally.
            self.rust_server = None
            return

        rust_server = self.get_rust_server_class().launch(
            self, frontend_cpu_share=frontend_cpu_share
        )
        rust_server.install_sigterm_drain(
            notify=drain_notify_name(port_args.instance_id),
            hold_drain_end=self._holds_rust_drain_end(),
        )
        self.rust_server = rust_server
        # The rust server *is* the ingress source: SchedulerRequestReceiver
        # drains its request ring (rust_server_mode) instead of a zmq socket.
        self.recv_from_tokenizer = rust_server
        # The idle loop parks on the request ring in the server's wait_request,
        # only with --sleep-on-idle or the Python MM fallback.
        self.idle_sleeper = RustServerIdleSleeper(
            rust_server, can_empty_cache=lambda: not self.pause_state.paused
        )

    def dump_requests_before_crash(self) -> None:
        """The embedded Rust server's ``--crash-dump-folder`` dump, written
        before this process goes down (the Python ``TokenizerManager`` writes
        its own when the parent gets ``SIGQUIT``)."""
        if self.rust_server is not None:
            self.rust_server.dump_requests_before_crash()

    def _holds_rust_drain_end(self) -> bool:
        """Whether this listener's drain ends only once every attention-DP
        listener closed (``RustServer.on_drain_rows``): its ``ShutdownReq``
        stops every rank. The DP groups share their drain state through the
        MLP-sync gather of every step, which PP > 1 and
        ``SGLANG_SCHEDULER_SKIP_ALL_GATHER`` do not run."""
        parallel = get_parallel()
        if parallel.attn_dp_size == 1 or parallel.tp_rank != 0:
            return False
        if (
            parallel.dp_size == 1
            and len(self.rust_server_endpoints) == parallel.attn_dp_size
            and self.require_mlp_sync
            and not should_skip_scheduler_all_gather(parallel.num_dp_ranks)
            and parallel.pp_size == 1
            and MLP_SYNC_CARRIES_DRAIN_STATE
        ):
            return True
        logger.warning(
            "rust server: no per-step MLP-sync gather between the attention-DP "
            "listeners; DP rank 0's drain ends once its own listener closed, so "
            "the other DP listeners' last requests may be cut"
        )
        return False

    def get_prefill_adder_class(self) -> type[PrefillAdder]:
        return UocrPrefillAdder if self.uocr_runtime is not None else PrefillAdder

    def get_rust_server_class(self) -> type[RustServer]:
        return RustServer

    def rust_server_tokenizer_path(self) -> str:
        return get_serving().tokenizer_path

    def _target_model_runner(self) -> "ModelRunner":
        # Spec workers have no .model_runner of their own.
        target_worker = (
            self.tp_worker.target_worker
            if isinstance(self.tp_worker, BaseSpecWorker)
            else self.tp_worker
        )
        return target_worker.model_runner

    def maybe_init_uocr_runtime(self) -> None:
        """Initialize Unlimited-OCR v2 split-document KV reuse and prefetch."""
        if not is_unlimited_ocr_v2(self.model_config.hf_config):
            return
        runner = self._target_model_runner()
        self.uocr_runtime = UocrSchedulerRuntime(
            tree_cache=self.tree_cache,
            crop_transfer=runner.model.crop_transfer,
            enable_overlap=self.enable_overlap,
            attn_backend=runner.attn_backend,
            early_embeddings=runner.model.early_embeddings,
            device=torch.device(runner.device),
            forward_stream=runner.forward_stream,
            tp_size=get_parallel().tp_size,
            decode_graph_io=lambda: resolve_uocr_decode_graph_io(
                runner.decode_cuda_graph_runner
            ),
            abort_windows=self._abort_uocr_doc_windows,
        )
        self.resolve_forward_inputs = self.uocr_runtime.resolve_forward_inputs

    # 【干什么】创建接收请求的组件。
    def init_request_receiver(self) -> None:
        # 默认用这个类。
        receiver_factory = SchedulerRequestReceiver
        # [略过] 长文档 OCR。
        if self.uocr_runtime is not None:
            # [略过] 换成专用的。partial：提前填好一部分参数。
            receiver_factory = partial(
                self.uocr_runtime.create_request_receiver,
                parallel=get_parallel(),
                attn_dp_enabled=self.attn_dp_enabled,
                mm_feature_transport=get_mm().mm_feature_transport,
            )
        # 创建。get_last_batch 传的是函数而不是值，这样每次都能拿到最新的 last_batch。
        self.request_receiver = receiver_factory(
            recv_from_tokenizer=self.recv_from_tokenizer,
            recv_from_rpc=self.ipc_channels.recv_from_rpc,
            recv_skipper=self.recv_skipper,
            input_blocker=self.input_blocker,
            mm_receiver=self.mm_receiver,
            server_args=self.server_args,
            model_config=self.model_config,
            max_recv_per_poll=self.max_recv_per_poll,
            request_retirer=self.request_retirer,
            get_last_batch=lambda: self.last_batch,
            rust_server_mode=envs.SGLANG_RUST_SERVER.get(),
            scripted_scheduler_hook=self.scripted_scheduler_hook,
            scheduler_stage_metrics=self.scheduler_stage_metrics,
        )

    def init_dp_attn_adapter(self) -> None:
        # Spec workers have no .model_runner of their own; the prefill graph
        # runner that votes belongs to the target model.
        target_worker = (
            self.tp_worker.target_worker
            if isinstance(self.tp_worker, BaseSpecWorker)
            else self.tp_worker
        )
        self.dp_attn_adapter = SchedulerDPAttnAdapter(
            model_runner=target_worker.model_runner,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            offload_tags=self.weight_updater.offload_tags,
            model_config=self.model_config,
            enable_overlap=self.enable_overlap,
            spec_algorithm=self.spec_algorithm,
            get_require_mlp_sync=lambda: self.require_mlp_sync,
            get_shutting_down=lambda: self.gracefully_exit,
            on_peer_shutdown=self.handle_peer_shutdown,
            **self._dp_drain_column_callbacks(),
        )

    def _dp_drain_column_callbacks(self) -> dict:
        """The listener drain state this rank gathers (``DPDrainColumn``), and
        on a listener-hosting rank what to do with every DP group's."""
        if self.rust_server is not None:
            return dict(
                get_drain_state=self.rust_server.drain_state,
                on_drain_rows=self.rust_server.on_drain_rows,
            )
        if envs.SGLANG_RUST_SERVER.get():
            return dict(get_drain_state=lambda: DRAIN_STATE_NO_LISTENER)
        return {}

    def _observed_storage(self):
        """The sub-pools the pool observers report: a unified pool's own
        storage, else the static pools described by their sizing."""
        global_tokens = self.max_total_num_tokens * self.kv_shard_widening
        if is_cp_sharded_padded():
            global_tokens = from_cp_sharded(global_tokens)
        return kv_storage_of(
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            shape=StaticPoolShape(
                has_window=self.is_hybrid_swa,
                has_state=self.is_hybrid_ssm,
                # Match the allocator and radix counters' logical units.
                token_capacity=global_tokens,
                full_tokens_per_layer=self.full_tokens_per_layer,
                swa_tokens_per_layer=self.swa_tokens_per_layer,
                window=self.sliding_window_size,
            ),
        )

    def window_token_capacities(self) -> Dict[str, int]:
        """Each window pool's token capacity by window name, as its usage gauges
        divide by; a draft's own window included."""
        return {
            usage.label: usage.capacity
            for usage in self._observed_storage().usage()
            if usage.metrics == "window"
        }

    def init_pool_stats_observer(self) -> None:
        self.pool_stats_observer = SchedulerPoolStatsObserver(
            tree_cache=self.tree_cache,
            storage=self._observed_storage(),
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            session_controller=self.session_controller,
            hisparse_coordinator=self.hisparse_coordinator,
            enable_hisparse=self.enable_hisparse,
        )

    def init_invariant_checker(self) -> None:
        self.invariant_checker = SchedulerInvariantChecker(
            disaggregation_mode=self.disaggregation_mode,
            page_size=self.logical_page_size,
            tree_cache=self.tree_cache,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            req_to_token_pool=self.req_to_token_pool,
            pool_stats_observer=self.pool_stats_observer,
            get_request_lists=self.request_lists,
            get_chunked_req=lambda: self.chunked_req,
            get_running_batches=lambda: (
                self.running_batch,
                *(self.running_mbs if get_parallel().pp_size > 1 else ()),
            ),
            get_pp_mbs=lambda: self.mbs if get_parallel().pp_size > 1 else (),
            # Hisparse pool counters diverge during host backup (see the
            # _get_swa_token_info clamp), and pending deferred KV releases hold
            # pages out of the allocator by design.
            get_skip_idle_pool_checks=lambda: (
                self.enable_hisparse
                or (
                    self.disaggregation_mode == DisaggregationMode.DECODE
                    and self.disagg_decode_transfer_queue.has_pending_deferred_releases()
                )
            ),
            scheduler_stage_metrics=self.scheduler_stage_metrics,
        )

    # 【干什么】创建减少垃圾回收开销的组件。
    def init_gc_freezer(self) -> None:
        """Freeze the heap when idle; warn on heap growth and frozen garbage."""
        # 空闲多少秒后执行，由配置决定。
        self.gc_freezer = GCFreezer(
            freeze_on_idle_secs=get_device().gc_freeze_on_idle_secs
        )

    def init_rank_consensus_checker(self) -> None:
        groups = []
        if self.attn_cp_group is not None and self.attn_tp_group is not None:
            groups += [self.attn_cp_group, self.attn_tp_group]
        else:
            groups += [self.tp_group]
        if self.pp_group is not None:
            groups += [self.pp_group]
        rank_consensus_checker.configure(groups)

    def init_kv_event_lora_names(self) -> None:
        """Init the table that maps lora_id to adapter name for KV events."""
        self.kv_event_lora_names = KvEventLoraNames.from_lora_refs(
            get_lora().lora_paths
        )

    def init_kv_events_publisher(self) -> None:
        self.kv_events_publisher = SchedulerKvEventsPublisher(
            kv_events_config=get_observability().kv_events_config,
            tree_cache=self.tree_cache,
            send_metrics_from_scheduler=self.ipc_channels.send_metrics_from_scheduler,
            max_running_requests=self.max_running_requests,
            max_total_num_tokens=self.max_total_num_tokens,
            get_stats=lambda: self.metrics_reporter.stats,
        )

    def init_load_publisher(self) -> None:
        # Router-facing load reporting; rank gating and no-op fallback live
        # inside the component. Same interval as the DP-balancing writer so
        # the two fire in phase and the load sink always reuses that snapshot
        # instead of walking the queues itself.
        self.load_publisher = SchedulerLoadPublisher(
            kv_events_config=get_observability().kv_events_config,
            load_publish_endpoint=get_observability().load_publish_endpoint,
            publish_interval=get_observability().load_snapshot_publish_interval,
        )

    def init_load_inquirer(self) -> None:
        self.total_prefill_uncached_tokens = 0
        self.total_prefill_busy_us = 0
        self.decode_moment_totals: list[float] = [0.0] * 6
        self._prev_step: Optional[Tuple[int, float, bool]] = None
        self._prev_prefill_end_ts: Optional[float] = None
        self._sched_idled = False
        global_tokens = self.max_total_num_tokens * self.kv_shard_widening
        if is_cp_sharded_padded():
            global_tokens = from_cp_sharded(global_tokens)
        self.load_inquirer = SchedulerLoadInquirer(
            disaggregation_mode=self.disaggregation_mode,
            server_args=self.server_args,
            # The worker reports logical DCP capacity; add KV shard widening.
            max_total_num_tokens=global_tokens,
            max_running_requests=self.max_running_requests,
            pool_stats_observer=self.pool_stats_observer,
            tp_worker=self.tp_worker,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            spec_algorithm=self.spec_algorithm,
            get_running_batch=lambda: self.running_batch,
            get_waiting_queue=lambda: self.waiting_queue,
            waiting_queue_prefix_matched=lambda: (
                self.policy.waiting_queue_prefix_matched(self.waiting_queue)
            ),
            get_recent_cache_hit_rate=lambda: (
                self.metrics_reporter.recent_cache_hit_rate
            ),
            get_stats=lambda: self.metrics_reporter.stats,
            get_chunked_req=lambda: self.chunked_req,
            get_request_lists=self.request_lists,
            get_disagg_decode_prealloc_queue=lambda: self.disagg_decode_prealloc_queue,
            get_spec_total_num_accept_tokens=lambda: (
                self.metrics_reporter.spec_total_num_accept_tokens
            ),
            get_spec_total_num_forward_ct=lambda: (
                self.metrics_reporter.spec_total_num_forward_ct
            ),
            get_total_prefill_uncached_tokens=lambda: (
                self.total_prefill_uncached_tokens
            ),
            get_total_prefill_busy_us=lambda: self.total_prefill_busy_us,
            get_decode_moment_totals=lambda: self.decode_moment_totals,
            get_waiting_storage_span=self.tree_cache.waiting_storage_span,
        )

    def init_kv_weight_version_tracker(self) -> None:
        self.kv_weight_version_tracker = KvWeightVersionTracker.maybe_create(
            server_args=self.server_args,
            model_config=self.model_config,
            allocator=self.token_to_kv_pool_allocator,
            req_to_token_pool=self.req_to_token_pool,
        )

    # 【干什么】创建把结果发给 detokenizer 的组件。
    def init_output_streamer(self) -> None:
        # 创建，并传入它需要的零件。
        self.output_streamer = self.get_output_streamer_class()(
            send_to_detokenizer=self.ipc_channels.send_to_detokenizer,
            tree_cache=self.tree_cache,
            server_args=self.server_args,
            is_generation=self.is_generation,
            spec_algorithm=self.spec_algorithm,
            disaggregation_mode=self.disaggregation_mode,
            skip_tokenizer_init=self.skip_tokenizer_init,
            enable_hicache_storage=lambda: (
                self.enable_hicache_storage or self.enable_lmcache
            ),
            rust_server=self.rust_server,
            uocr_runtime=self.uocr_runtime,
        )

    # 【干什么】用哪个类。子类可以改掉它。
    def get_output_streamer_class(self) -> type[SchedulerOutputStreamer]:
        # 默认的类。
        return SchedulerOutputStreamer

    # [略过] 【干什么】创建"延后发送结果"的组件。
    def init_deferred_responses(self) -> None:
        # [略过] 创建，并告诉它失败时怎么取消请求。
        self.deferred_responses = DeferredResponses(
            disaggregation_mode=self.disaggregation_mode,
            output_streamer=self.output_streamer,
            request_retirer=self.request_retirer,
            send_abort=lambda req, finished_reason: self.send_abort_output(
                make_abort_req(req, finished_reason=finished_reason), req
            ),
        )

    # [略过] 【干什么】先不发送这条请求的结果，等 completion 完成。
    def defer_response(self, req: Req, completion: ResponseCompletion) -> None:
        """Hold a finished response until completion; see deferred_output."""
        # [略过] 交给组件。
        self.deferred_responses.defer(req, completion)

    def init_beam_coordinator(self) -> None:
        self.beam_coordinator = BeamCoordinator(
            model_config=self.model_config,
            spec_algorithm=self.spec_algorithm,
            dllm_enabled=self.dllm_config is not None,
            max_req_len=self.max_req_len,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            future_map=self.future_map,
        )

    # 【干什么】创建负责结束请求的组件。
    def init_request_retirer(self) -> None:
        # 结束一条请求要释放 KV、通知主进程等，这里传入需要的零件。
        self.request_retirer = RequestRetirer(
            tree_cache=self.tree_cache,
            beam_coordinator=self.beam_coordinator,
            hisparse_coordinator=self.hisparse_coordinator,
            uocr_runtime=self.uocr_runtime,
            send_abort_output=self.send_abort_output,
            stream_output=self.output_streamer.stream_output,
        )

    def maybe_init_decode_offload_manager(self) -> None:
        self.decode_offload_manager = None
        if decode_offloads_kvcache():
            self.decode_offload_manager = DecodeKVCacheOffloadManager(
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                tp_group=self.dp_tp_cpu_group,
                tree_cache=self.tree_cache,
                request_retirer=self.request_retirer,
            )

    def init_batch_result_processor(self) -> None:
        self.batch_result_processor = SchedulerBatchResultProcessor(
            is_generation=self.is_generation,
            disaggregation_mode=self.disaggregation_mode,
            model_config=self.model_config,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            hisparse_coordinator=self.hisparse_coordinator,
            req_to_token_pool=self.req_to_token_pool,
            kv_weight_version_tracker=self.kv_weight_version_tracker,
            decode_offload_manager=self.decode_offload_manager,
            metrics_collector=self.metrics_collector,
            metrics_reporter=self.metrics_reporter,
            draft_worker=self.draft_worker,
            model_worker=self.model_worker,
            logprob_result_processor=SchedulerLogprobResultProcessor(
                model_config=self.model_config
            ),
            output_streamer=self.output_streamer,
            beam_coordinator=self.beam_coordinator,
            request_retirer=self.request_retirer,
            abort_request=self.abort_request,
            uocr_runtime=self.uocr_runtime,
            prefill_launched_reqs=self.prefill_launched_reqs,
            still_in_batch=self.still_in_batch,
        )

    # 【干什么】创建查询和修改内部状态的组件。
    def init_internal_state(self) -> None:
        # 直接传入调度器自己，它需要读取各种状态。
        self.internal_state = SchedulerInternalStateController(
            scheduler=self,
            record_step_time=RECORD_STEP_TIME,
        )

    def init_req_max_new_tokens(self, req):
        # PD prefill never decodes: budget the single handoff token and return
        # before the clamps, which could only lower it to a dummy prefill-only
        # 0. Constant output: every PP rank must derive the same
        # sampling_params (rank consensus hashes them).
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            req.sampling_params.max_new_tokens = 1
            # min <= max invariant; EOS stays legal as the handoff token
            # unless the user set min_new_tokens.
            req.sampling_params.min_new_tokens = min(
                req.sampling_params.min_new_tokens, 1
            )
            return
        input_len = len(req.origin_input_ids)
        max_new_tokens = (
            req.sampling_params.max_new_tokens
            if req.sampling_params.max_new_tokens is not None
            else 1 << 30
        )
        if self.max_new_tokens_limit is not None and self.max_new_tokens_limit > 0:
            if max_new_tokens > self.max_new_tokens_limit:
                logger.warning(
                    f"Capping max_new_tokens of request {req.rid} to "
                    f"SGLANG_MAX_NEW_TOKENS_LIMIT={self.max_new_tokens_limit} "
                    f"(requested: {req.sampling_params.max_new_tokens})."
                )
            max_new_tokens = min(max_new_tokens, self.max_new_tokens_limit)

        # max_req_len is the largest number of tokens that can be forwarded for
        # one request. The last generated token is sampled but never forwarded,
        # so a request may generate max_req_len - input_len + 1 tokens.
        context_max_new_tokens = self.max_req_len - input_len + 1

        # Keep this bound consistent with PrefillAdder's admission budget.
        max_new_tokens = max(
            0,
            min(
                max_new_tokens,
                context_max_new_tokens,
            ),
        )
        # PrefillAdder reserves one page per shard; the allocator reserves one.
        # Subtract the other N - 1 pages to keep queue admission schedulable.
        token_capacity = (
            self.max_total_num_tokens * self.kv_shard_widening
            - self.page_size * (self.kv_shard_widening - 1)
        )
        if is_cp_sharded_padded():
            token_capacity = from_cp_sharded(token_capacity)
            # (-input_len) % size is padding to the next multiple of size.
            # Replace physical-page padding and decode headroom with a CP group.
            group_size = self.logical_page_size
            group_padding = (-input_len) % group_size
            page_padding = (-input_len) % self.page_size
            extra_padding = group_padding - page_padding
            extra_headroom = group_size - self.page_size
            token_capacity -= extra_padding + extra_headroom
        retirement = window_retirement(
            shares_prefixes=self.tree_cache.supports_prefix_sharing()
        )
        max_new_tokens = self.token_to_kv_pool_allocator.max_new_tokens_for_memory(
            input_len,
            max_new_tokens,
            token_capacity=token_capacity,
            sliding_window_size=self.sliding_window_size,
            chunk_size=self.chunked_prefill_size,
            prefill_retire_lag=retirement.prefill_retire_lag,
            decode_retire_lag=retirement.decode_retire_lag,
            eviction_interval=retirement.eviction_interval,
            checkpoint_interval=self.tree_cache.window_checkpoint_interval(),
            # Admission cuts a chunk on this alignment, so no smaller chunk runs.
            chunk_align=self.truncation_align_size,
        )
        if max_new_tokens is None:
            req.set_finish_with_abort(
                f"Request prompt exceeds the KV memory budget: input_len={input_len}."
            )
            max_new_tokens = 0

        req.sampling_params.max_new_tokens = max(0, max_new_tokens)
        # Clipping above can push max_new_tokens below min_new_tokens, which
        # would suppress EOS for the whole generation. Restore the invariant.
        if req.sampling_params.min_new_tokens > req.sampling_params.max_new_tokens:
            req.sampling_params.min_new_tokens = req.sampling_params.max_new_tokens

    def _process_and_broadcast_mm_inputs(
        self,
        raw_mm_inputs,
    ):
        """Materialize MultimodalInputs once on the entry rank and broadcast to others.

        Entry rank:
        - constructs MultimodalInputs.from_processor_output() once
        - broadcasts to other ranks in self.cpu_group (if world_size > 1)

        Non-entry ranks:
        - receive the object via broadcast (if world_size > 1)
        - otherwise (single-rank / no group) fall back to local from_processor_output

        Returns:
            MultimodalInputs | None

        Raises:
            _MultimodalInputProcessingError: The entry rank could not build the
                request's multimodal inputs. The same error is broadcast to all
                ranks before it is raised.
        """
        if raw_mm_inputs is None:
            return None

        group_world_size = 1
        try:
            if (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and self.dp_tp_cpu_group is not None
            ):
                group_world_size = torch.distributed.get_world_size(
                    group=self.dp_tp_cpu_group
                )
        except Exception as e:
            logger.warning(
                f"Failed to get world size in mm_inputs handling with {e}, fallback to 1."
            )

        # In case tp size > 1, all the Scheduler TP ranks runs the duplicated computing
        # process in CPU which occupies the main thread CPU cycle. This computing logic
        # merely needs to be run on TP0 and be broadcast to other TP ranks.
        # Since the Scheduler is single-threaded, any large CPU cost will impact
        # handling of other messages. For example, CPU hits 99.9% can significantly
        # increase the CUDA kernel launch time.
        result = None
        if self.dp_tp_group.rank_in_group == 0:
            try:
                result = _MultimodalInputBroadcast(
                    inputs=MultimodalInputs.from_processor_output(
                        raw_mm_inputs,
                        requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
                    )
                )
            except Exception as error:
                result = _MultimodalInputBroadcast(
                    error=(
                        "Multimodal input processing failed on the TP entry rank: "
                        f"{type(error).__name__}: {error}"
                    )
                )

            # Broadcast either the prepared inputs or the request-local error.
            if group_world_size > 1:
                obj_list = [result]
                torch.distributed.broadcast_object_list(
                    obj_list,
                    src=self.dp_tp_group.first_rank,
                    group=self.dp_tp_cpu_group,
                )
                result = obj_list[0]
        else:
            # Non-entry ranks: receive if group size > 1; otherwise materialize locally.
            if group_world_size > 1:
                obj_list = [None]
                torch.distributed.broadcast_object_list(
                    obj_list,
                    src=self.dp_tp_group.first_rank,
                    group=self.dp_tp_cpu_group,
                )
                result = obj_list[0]
            else:
                result = _MultimodalInputBroadcast(
                    inputs=MultimodalInputs.from_processor_output(
                        raw_mm_inputs,
                        requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
                    )
                )

        if result.error is not None:
            raise _MultimodalInputProcessingError(result.error)
        return result.inputs

    def _get_multimodal_inputs(self, mm_inputs):
        if isinstance(mm_inputs, MMInputsProcessError):
            raise _MultimodalInputProcessingError(mm_inputs.message)
        if isinstance(mm_inputs, MultimodalInputs):
            return mm_inputs

        if get_mm().enable_broadcast_mm_inputs_process:
            return self._process_and_broadcast_mm_inputs(mm_inputs)
        return MultimodalInputs.from_processor_output(
            mm_inputs,
            requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
        )

    @staticmethod
    def _try_apply_padded_mm_input_ids(recv_req, req, image_inputs) -> bool:
        """setup origin_input_ids with trying to reuse existing MultimodalInputs.padded_input_ids first,
        if absent, call pad_input_ids_func"""
        padded_input_ids = image_inputs.padded_input_ids
        if padded_input_ids is None or recv_req.input_ids is None:
            return False

        recv_input_len = len(recv_req.input_ids)
        if len(padded_input_ids) != recv_input_len:
            return False

        prefix_len = len(req.origin_input_ids) - recv_input_len
        if prefix_len < 0:
            return False

        padded_input_ids = array("q", padded_input_ids)
        if prefix_len == 0:
            req.origin_input_ids = padded_input_ids
        else:
            req.origin_input_ids = req.origin_input_ids[:prefix_len] + padded_input_ids
        return True

    def _maybe_compute_mrope_positions(self, req) -> None:
        """Compute M-RoPE positions when they are missing (e.g. gRPC preprocessed path)."""
        if self._mm_processor is None:
            return
        mm = req.multimodal_inputs
        if mm is None or mm.mrope_positions is not None:
            return

        mrope_positions, mrope_position_delta = (
            self._mm_processor.compute_mrope_positions(
                req.origin_input_ids, mm.mm_items
            )
        )
        if mrope_positions is not None:
            mm.mrope_positions = mrope_positions
            mm.mrope_position_delta = mrope_position_delta

    def _record_kv_event_lora_name(self, req: Req, lora_name: Optional[str]) -> None:
        # Keyed by the final extra_key, so it must run after elastic namespacing.
        # Only a cache whose events are taken prunes the table.
        if (
            self.kv_events_publisher.enable_kv_cache_events
            and self.tree_cache.supports_prefix_sharing()
        ):
            self.kv_event_lora_names.register(req, lora_name)

    def _maybe_namespace_elastic_radix_cache(self, req: Req) -> None:
        if (
            get_exec().moe.elastic_ep_backend is None
            or not self.tree_cache.supports_prefix_sharing()
        ):
            return

        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        inst = ElasticEPStateManager.instance()
        if inst is None:
            return

        namespace = f"elastic_ep_size={ElasticEPStateManager.get_effective_ep_size()}"
        if req.extra_key:
            req.extra_key = f"{req.extra_key}|{namespace}"
        else:
            req.extra_key = namespace

        if self._last_logged_elastic_radix_namespace != namespace:
            self._last_logged_elastic_radix_namespace = namespace
            logger.debug(
                "[Elastic EP][scale] radix cache namespace is now %s",
                namespace,
            )

    def _maybe_clear_mm_inputs(self, batch: ScheduleBatch) -> None:
        for req in batch.reqs:
            if req.finished():
                self._release_mm_inputs(req)

    def _release_mm_inputs(self, req: Req) -> None:
        if not (mm_inputs := req.multimodal_inputs):
            return
        # For session requests, keep mm_inputs for the next request
        if req.session:
            if isinstance(req.finished_reason, FINISH_ABORT):
                req.release_mm_inputs_on_abort()
            return
        # For non-session requests, clear features and mm_inputs
        mm_inputs.release_features()
        req.multimodal_inputs = None

    def _create_generation_req(
        self, recv_req: TokenizedGenerateReqInput, *args, **kwargs
    ) -> Req:
        """Extension point for request-local state, including session requests."""
        return Req(*args, **kwargs)

    def handle_generate_request(
        self,
        recv_req: TokenizedGenerateReqInput,
        *,
        mm_input_error: Optional[str] = None,
    ):
        with ExitStack() as mm_cleanup:
            if isinstance(
                recv_req.mm_inputs, (MultimodalInputs, MultimodalProcessorOutput)
            ):
                for item in recv_req.mm_inputs.mm_items:
                    mm_cleanup.callback(item.release_transport_proxies)
            self._handle_generate_request(
                recv_req, mm_cleanup, mm_input_error=mm_input_error
            )

    def _handle_generate_request(
        self,
        recv_req: TokenizedGenerateReqInput,
        mm_cleanup: ExitStack,
        *,
        mm_input_error: Optional[str] = None,
    ):
        # Route: normal request / session request / session-not-found
        session_id = (
            recv_req.session_params.id if recv_req.session_params is not None else None
        )
        if recv_req.bootstrap_port is None:
            recv_req.bootstrap_port = get_disagg().disaggregation_bootstrap_port
        # Radix-native sessions use only the top-level session_id.
        radix_native_session = (
            recv_req.session_id is not None and self.enable_session_radix_cache
        )

        if session_id is None or radix_native_session:
            # Normal non-session request, or a radix-native session request
            if recv_req.input_embeds is not None:
                # Generate fake input_ids based on the length of input_embeds
                seq_length = len(recv_req.input_embeds)
                recv_req.input_ids = array("q", [1]) * seq_length

            is_beam = BeamCoordinator.request_beam_width(recv_req) > 1
            req = self._create_generation_req(
                recv_req,
                recv_req.rid,
                recv_req.input_text,
                recv_req.input_ids,
                recv_req.sampling_params,
                return_logprob=recv_req.return_logprob,
                top_logprobs_num=recv_req.top_logprobs_num,
                token_ids_logprob=recv_req.token_ids_logprob,
                return_sampling_mask=recv_req.return_sampling_mask,
                sampling_logprobs_mode=recv_req.sampling_logprobs_mode,
                return_flat_raw_top_logprobs=recv_req.return_flat_raw_top_logprobs,
                stream=recv_req.stream,
                lora_id=recv_req.lora_id,
                session_id=recv_req.session_id,
                input_embeds=recv_req.input_embeds,
                positional_embed_overrides=recv_req.positional_embed_overrides,
                token_type_ids=recv_req.token_type_ids,
                custom_logit_processor=recv_req.custom_logit_processor,
                require_reasoning=recv_req.require_reasoning,
                return_hidden_states=recv_req.return_hidden_states,
                return_routed_experts=recv_req.return_routed_experts,
                routed_experts_start_len=recv_req.routed_experts_start_len,
                return_indexer_topk=recv_req.return_indexer_topk,
                eos_token_ids=self.model_config.hf_eos_token_id,
                bootstrap_host=recv_req.bootstrap_host,
                bootstrap_port=recv_req.bootstrap_port,
                bootstrap_room=recv_req.bootstrap_room,
                disagg_mode=self.disaggregation_mode,
                routed_dp_rank=recv_req.routed_dp_rank,
                disagg_prefill_dp_rank=recv_req.disagg_prefill_dp_rank,
                kv_hints=recv_req.kv_hints,
                vocab_size=self.model_config.vocab_size,
                priority=recv_req.priority,
                metrics_collector=(
                    self.metrics_collector
                    if self.metrics_reporter.enable_metrics
                    else None
                ),
                routing_key=recv_req.routing_key,
                extra_key=recv_req.extra_key,
                cache_salt=recv_req.cache_salt,
                http_worker_ipc=recv_req.http_worker_ipc,
                dllm_config=self.dllm_config,
                time_stats=recv_req.time_stats,
                multi_item_delimiter_indices=recv_req.multi_item_delimiter_indices,
                token_indices_to_pool=recv_req.token_indices_to_pool,
            )
            req.tokenizer = self.tokenizer

            if radix_native_session:
                req.session_generation = self.tree_cache.ensure_session_generation(
                    recv_req.session_id
                )

            if is_beam:
                error_msg = self.beam_coordinator.validate_and_init(req, recv_req)
                if error_msg:
                    logger.error(error_msg)
                    prepare_abort(req, error_msg, status_code=HTTPStatus.BAD_REQUEST)
                    self.request_retirer.retire_unadmitted(req)
                    return

            if self.disaggregation_mode != DisaggregationMode.NULL:
                # Invalid request for disaggregated mode
                if (
                    recv_req.bootstrap_room is None
                    and self.transfer_backend != TransferBackend.FAKE
                ):
                    error_msg = (
                        f"Invalid request: Disaggregated request received without "
                        f"bootstrap room id. {req.rid=}"
                    )
                    logger.error(error_msg)
                    prepare_abort(req, error_msg, status_code=HTTPStatus.BAD_REQUEST)
                    self.request_retirer.retire_unadmitted(req)
                    return

        elif (
            session_id in self.session_controller
            and not self.session_controller.get(session_id).close_on_finish
        ):
            # Session exists and is not closing: create request from session
            session = self.session_controller.get(session_id)
            req = session.create_req(
                recv_req,
                self.tokenizer,
                self.model_config.vocab_size,
                eos_token_ids=self.model_config.hf_eos_token_id,
                disagg_mode=self.disaggregation_mode,
                req_factory=partial(self._create_generation_req, recv_req),
            )
            if self.enable_session_radix_cache:
                req.session_generation = self.tree_cache.ensure_session_generation(
                    session_id
                )
            # TODO: set trace context
            if self.metrics_reporter.enable_metrics:
                req.time_stats.set_metrics_collector(self.metrics_collector)
            if isinstance(req.finished_reason, FINISH_ABORT):
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

        else:
            # Session not found, or session is closing
            if session_id in self.session_controller:
                error_msg = (
                    f"Invalid request: close was requested for session {session_id}"
                )
            else:
                error_msg = f"Invalid request: session id {session_id} does not exist"
            req = self._create_generation_req(
                recv_req,
                recv_req.rid,
                recv_req.input_text,
                recv_req.input_ids,
                recv_req.sampling_params,
                vocab_size=self.model_config.vocab_size,
                http_worker_ipc=recv_req.http_worker_ipc,
            )
            req.tokenizer = self.tokenizer
            req.set_finish_with_abort(error_msg)
            self.init_req_max_new_tokens(req)
            self._add_request_to_queue(req)
            return

        if recv_req.pp_prefetch_ticketed is True:
            self.tree_cache.bind_prefetch_ticket(req.rid)
        self._maybe_namespace_elastic_radix_cache(req)
        self._record_kv_event_lora_name(req, recv_req.lora_name)

        if mm_input_error is not None:
            req.set_finish_with_abort(
                mm_input_error,
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                err_type="InternalServerError",
            )
            self.init_req_max_new_tokens(req)
            self._add_request_to_queue(req)
            return

        if error_msg := self.validate_dllm_request(req):
            finished_reason = {
                "type": "abort",
                "status_code": HTTPStatus.BAD_REQUEST,
                "message": error_msg,
            }
            req.time_stats.trace_ctx.abort(abort_info=finished_reason)
            self.request_retirer.abort(
                req,
                reason=FINISH_ABORT(error_msg, HTTPStatus.BAD_REQUEST),
                finished_reason=finished_reason,
            )
            return

        if (
            isinstance(self.spec_algorithm, SpeculativeAlgorithm)
            and self.spec_algorithm.uses_block_verify()
        ):
            if self.spec_algorithm.is_dfly():
                error_msg = validate_dfly_request(
                    req,
                    targets_hy4_flash=dfly_targets_hy4_flash(
                        self.model_config.hf_config.architectures
                    ),
                )
                # A queued abort still prefills and samples with the refused feature.
                if error_msg is not None:
                    self._reject_bad_request(req, error_msg)
                    return
            else:
                error_msg = validate_dflash_request(
                    req,
                    enable_overlap=self.enable_overlap,
                )
                if error_msg is not None:
                    req.set_finish_with_abort(error_msg)
                    self.init_req_max_new_tokens(req)
                    self._add_request_to_queue(req)
                    return

        if self.spec_algorithm.is_uno():
            error_msg = validate_uno_request(req)
            if error_msg is not None:
                req.set_finish_with_abort(error_msg)
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

        if (
            isinstance(self.spec_algorithm, SpeculativeAlgorithm)
            and self.spec_algorithm.is_some()
            and req.sampling_params.min_p > 0
        ):
            error_msg = (
                f"min_p is not supported with {self.spec_algorithm.name} "
                "speculative decoding; "
                "disable min_p or speculative decoding."
            )
            req.set_finish_with_abort(error_msg)
            self.init_req_max_new_tokens(req)
            self._add_request_to_queue(req)
            return

        if (
            self.disaggregation_mode != DisaggregationMode.NULL
            and req.return_logprob
            and req.logprob.top_logprobs_num
            > get_disagg().disaggregation_max_top_logprobs_num
        ):
            self._reject_bad_request(
                req,
                f"top_logprobs_num {req.logprob.top_logprobs_num} exceeds "
                "disaggregation metadata capacity "
                f"{get_disagg().disaggregation_max_top_logprobs_num}. Lower "
                "top_logprobs_num or raise --disaggregation-max-top-logprobs-num "
                "on prefill and decode.",
            )
            return

        if req.return_sampling_mask:
            if (
                self.disaggregation_mode != DisaggregationMode.NULL
                and not self.disagg_metadata_buffers.enable_sampling_mask
            ):
                self._reject_bad_request(
                    req,
                    "return_sampling_mask requires "
                    "SGLANG_ENABLE_DISAGG_SAMPLING_MASK=1 on both prefill and "
                    "decode servers when using disaggregated serving.",
                )
                return
            top_k = req.sampling_params.top_k
            sampling_mask_cap = self.server_args.sampling_mask_max_tokens
            if top_k != 1 and not (1 < top_k <= sampling_mask_cap):
                error_msg = (
                    "return_sampling_mask requires top_k=1 for greedy sampling "
                    f"or finite 1 < top_k <= {sampling_mask_cap}; got top_k="
                    f"{top_k}. Lower top_k or increase "
                    "--sampling-mask-max-tokens."
                )
                self._reject_bad_request(req, error_msg)
                return

        if req.return_sampling_mask and not self.spec_algorithm.is_none():
            error_msg = validate_spec_sampling_mask_request(req, self.spec_algorithm)
            if error_msg is not None:
                self._reject_bad_request(req, error_msg)
                return

        # Handle multimodal inputs
        if recv_req.mm_inputs is not None:
            try:
                image_inputs = self._get_multimodal_inputs(recv_req.mm_inputs)
            except _MultimodalInputProcessingError as error:
                req.set_finish_with_abort(
                    str(error),
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                    err_type="InternalServerError",
                )
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

            SessionController.adjust_mm_offsets(recv_req, req, image_inputs)

            # The following steps are already fast, execute locally on each rank.
            # Expand a single image token into multiple dummy tokens for receiving image embeddings.
            # The pad function is model-specific and can be None for some backends.
            if (
                not self._try_apply_padded_mm_input_ids(recv_req, req, image_inputs)
                and self.pad_input_ids_func
            ):
                req.origin_input_ids = duplicate_pad_mm_input_ids(
                    req.origin_input_ids, image_inputs, self.pad_input_ids_func
                )
            req.extend_image_inputs(image_inputs)
            # the request now owns cleanup, including rejection after padding
            mm_cleanup.pop_all()
            self._maybe_compute_mrope_positions(req)

            if len(req.origin_input_ids) >= self.max_req_input_len:
                req.set_finish_with_abort(
                    error_msg=(
                        "Multimodal prompt is too long after expanding multimodal tokens. "
                        f"After expanding {len(req.origin_input_ids_unpadded)=} => {len(req.origin_input_ids)} >= {self.max_req_input_len}."
                    )
                )
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

        # initialize before returning
        self.init_req_max_new_tokens(req)

        # Validate prompt length
        error_msg = validate_input_length(
            req,
            self.max_req_input_len,
            get_serving().allow_auto_truncate,
        )
        if error_msg:
            req.set_finish_with_abort(error_msg)
            self._add_request_to_queue(req)
            return

        if not recv_req.return_logprob and recv_req.logprob_start_len != -1:
            # When return_logprob is False, logprob_start_len should be ignored
            recv_req.logprob_start_len = -1

        if recv_req.logprob_start_len == -1:
            if recv_req.return_logprob and recv_req.token_ids_logprob is None:
                # If logprob is required but neither token_ids_logprob nor logprob_start_len is
                # set, return the logprobs for output tokens by default
                req.logprob_start_len = len(req.origin_input_ids)
            elif req.is_prefill_only:
                # For prefill-only requests with logprob_start_len == -1, set logprob_start_len
                # beyond input sequence to skip input logprob computation entirely
                req.logprob_start_len = len(req.origin_input_ids)
            else:
                # If return_logprob is False, only the last token requires logprob computation
                req.logprob_start_len = -1
        else:
            req.logprob_start_len = recv_req.logprob_start_len

        if req.logprob_start_len > len(req.origin_input_ids):
            error_msg = f"{req.logprob_start_len=} is higher than the number of input tokens {len(req.origin_input_ids)=}. Please use a smaller logprob_start_len."
            req.logprob_start_len = -1
            req.set_finish_with_abort(error_msg)
            self._add_request_to_queue(req)
            return

        if (
            get_device().mlx_enable_sampling
            and req.return_logprob
            and 0 <= req.logprob_start_len < len(req.origin_input_ids)
        ):
            # The MLX sampling path computes output logprobs only; the
            # prefill result carries no input_token_logprobs, so letting
            # this through would crash output processing.
            error_msg = (
                "Prompt input logprobs (logprob_start_len) are not supported "
                "on the MLX sampling path; omit logprob_start_len to get "
                "output logprobs."
            )
            req.logprob_start_len = -1
            req.set_finish_with_abort(error_msg)
            self._add_request_to_queue(req)
            return

        if recv_req.return_routed_experts:
            error_msg = None
            if recv_req.routed_experts_start_len < 0:
                error_msg = (
                    f"{recv_req.routed_experts_start_len=} is lower than 0. "
                    "Please use a non-negative routed_experts_start_len."
                )

            if recv_req.routed_experts_start_len > len(req.origin_input_ids):
                error_msg = (
                    f"{recv_req.routed_experts_start_len=} is higher than the "
                    f"number of input tokens {len(req.origin_input_ids)=}. Please "
                    f"use a smaller routed_experts_start_len."
                )

            if error_msg is not None:
                req.set_finish_with_abort(error_msg)
                self._add_request_to_queue(req)
                return

        self._bind_pp_arrival_prefetch(req, recv_req)

        # Expected here too: the grammar queue holds it before it is queued.
        self.invariant_checker.expect_output(req)
        added_to_grammar_queue = self.grammar_manager.process_req_with_grammar(req)
        if not added_to_grammar_queue:
            self._add_request_to_queue(req)

    def _bind_pp_arrival_prefetch(self, req: Req, recv_req) -> None:
        """PP0 decides the request's L3 ticket on arrival; every stage takes the
        prefix match behind that decision at the same step."""
        controller = self.tree_cache.cache_controller
        if controller is None or controller.pp_prefetch_command_group is None:
            return
        if get_parallel().pp_rank == 0:
            recv_req.pp_prefetch_ticketed = bool(self._prefetch_kvcache(req))
            self.tree_cache.bind_prefetch_ticket(req.rid, recv_req.pp_prefetch_ticketed)
            return
        # PP0's ticket match refreshes the LRU and may split a node. A request the
        # grammar queue holds back is enqueued (and matched) steps later, so take
        # the same match here or the stages' trees drift apart in between.
        req.init_next_round_input(self.tree_cache, cow_mamba=False)

    # 【干什么】处理一批生成请求。
    def handle_batch_generate_request(
        self,
        # 一批分好词的请求。
        recv_req: BatchTokenizedGenerateReqInput,
    ):
        """Handle optimized batch generate request."""
        logger.debug(f"Processing batch generate request with {len(recv_req)} requests")

        # 逐条处理。
        # Process each request in the batch
        for tokenized_req in recv_req:
            # 和单条请求走同一个函数。合成一批只是为了减少收发次数，
            # 会不会一起执行由调度决定。
            self.handle_generate_request(tokenized_req)

    def _prefetch_kvcache(self, req: Req, storage_hit_end: Optional[int] = None):
        if self.enable_unified_cache_external_linker:
            return self.tree_cache.linker.prefetch(req)
        if self.enable_hicache_storage or self.enable_lmcache:
            req.init_next_round_input(self.tree_cache, cow_mamba=False)
            tree_cache = self.tree_cache
            buffer_mode = get_memory().hicache_host_memory_mode == "buffer_only"
            last_host_node = req.last_host_node
            # Buffer mode host-backups nothing, so match_prefix anchors at
            # root; re-anchor on the deepest device node. The anchor is only
            # read for hash/extra-key context here (never locked), so a device
            # node serves. Cache mode keeps the is_backuped gate below: its
            # write-through prefix is contiguous from root, so an unbacked
            # anchor means a guaranteed storage miss.
            if (
                buffer_mode
                and tree_cache.is_root(last_host_node)
                and not tree_cache.is_root(req.last_node)
            ):
                last_host_node = req.last_node

            matched_len = req.prefix_len + req.host_hit_length
            req.storage_prefetch_last_match_len = matched_len

            if (
                tree_cache.is_backuped(last_host_node)
                or tree_cache.is_root(last_host_node)
                or (
                    buffer_mode
                    and tree_cache.get_last_hash_value(last_host_node) is not None
                )
            ):
                match_end = storage_prefetch_end(
                    tree_cache,
                    req,
                    req._compute_max_prefix_len(len(req.full_untruncated_fill_ids)),
                )
                new_input_tokens = req.full_untruncated_fill_ids[matched_len:match_end]
                prefix_keys = (
                    tree_cache.get_prefix_hash_values(last_host_node)
                    if tree_cache.hicache_storage_pass_prefix_keys
                    else None
                )
                return tree_cache.prefetch_from_storage(
                    req.cache_request_handle,
                    last_host_node,
                    new_input_tokens,
                    tree_cache.get_last_hash_value(last_host_node),
                    prefix_keys,
                    matched_prefix_tokens=req.full_untruncated_fill_ids[:matched_len],
                    extra_key=req.extra_key,
                    cache_salt=req.cache_salt,
                    storage_hit_end=storage_hit_end,
                )

    def _process_storage_prefetch_retries(self):
        """Issue due L3 attempts in the current waiting-queue order."""
        retries = self.tree_cache.storage_prefetch_retries
        if retries is None:
            return
        memory = get_memory()
        for req, storage_hit_end in retries.pop_ready(
            self.waiting_queue,
            memory.hicache_storage_prefetch_retry_poll_interval,
            memory.hicache_storage_prefetch_retry_max_attempts,
        ):
            self._retry_storage_prefetch(req, storage_hit_end)

    def _retry_storage_prefetch(
        self, req: Req, storage_hit_end: Optional[int] = None
    ) -> None:
        req.storage_prefetch_retry_attempts += 1
        max_attempts = get_memory().hicache_storage_prefetch_retry_max_attempts
        if req.storage_prefetch_retry_attempts >= max_attempts:
            logger.warning(
                "HiCache storage prefetch reissue cap reached req=%s attempts=%d; "
                "the request is admitted without further L3 lookups",
                req.rid,
                req.storage_prefetch_retry_attempts,
            )
        else:
            logger.debug(
                "HiCache storage prefetch re-issue req=%s attempt=%d",
                req.rid,
                req.storage_prefetch_retry_attempts,
            )
        self._prefetch_kvcache(req, storage_hit_end)

    def _prefetch_after_device_hit_loss(self, req: Req) -> bool:
        """Re-query an L3 range newly exposed by queue-time device eviction."""
        previous_match_len = req.storage_prefetch_last_match_len
        buffer_pipeline = self.tree_cache.buffer_pipeline
        if not previous_match_len or (
            buffer_pipeline is not None
            and buffer_pipeline.has_staged(req.cache_request_handle)
        ):
            return False
        current_match_len = req.prefix_len + req.host_hit_length
        if current_match_len >= previous_match_len:
            return False
        if (
            req.storage_prefetch_retry_attempts
            >= get_memory().hicache_storage_prefetch_retry_max_attempts
        ):
            # Past the re-issue cap the shorter live match is admitted as is.
            req.storage_prefetch_last_match_len = current_match_len
            return False
        logger.warning(
            "HiCache device prefix shrank before admission req=%s "
            "lookup_match=%d current_match=%d; reissuing storage lookup",
            req.rid,
            previous_match_len,
            current_match_len,
        )
        self._retry_storage_prefetch(req)
        return True

    def _add_request_to_queue(
        self,
        req: Req,
        is_retracted: bool = False,
    ):
        """Queue a request, moving it out of the list it is in, if any. One
        refused at the door (an abort, the queue limit, the KV capacity) is
        finished and leaves for no list."""
        # Every request the scheduler keeps owes its output from here; one rejected
        # at intake without being queued sends it in the call that built it.
        self.invariant_checker.expect_output(req)
        if not self._set_or_validate_priority(req):
            return
        if is_retracted:
            req.storage_prefetch_retry_attempts = 0
            req.storage_prefetch_last_match_len = None
            req.staged_prefetch_plan = None
        if self.disaggregation_mode == DisaggregationMode.NULL:
            if self._abort_on_queued_limit(req):
                return
            self._prefetch_kvcache(req)
            if self.uocr_runtime is None:
                move([req], self.waiting_queue)
            elif not self.uocr_runtime.enqueue(
                self.waiting_queue, req, is_retracted=is_retracted
            ):
                return
            req.time_stats.set_wait_queue_entry_time()
            req.arrival_processed_tokens = self.processed_tokens_counter
        elif self.disaggregation_mode == DisaggregationMode.PREFILL:
            self._prefetch_kvcache(req)
            self.disagg_prefill_bootstrap_queue.add(
                req, self.model_config.num_key_value_heads
            )
            req.time_stats.set_prefill_bootstrap_queue_entry_time()
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            self.disagg_decode_prealloc_queue.add(req, is_retracted=is_retracted)
            if not is_retracted:
                req.time_stats.set_decode_prealloc_queue_entry_time()
            else:
                # Restart the queue wait here;
                # move_resumed() re-queues the request without stamping it.
                req.time_stats.set_wait_queue_entry_time()
        else:
            raise ValueError(f"Invalid {self.disaggregation_mode=}")

    # 【干什么】请求不合法，直接返回 400，不进入队列。
    def _reject_bad_request(self, req: Req, error_msg: str) -> None:
        """Return a validation error as a 400 without running the model."""
        logger.error(f"{error_msg}, {req.rid=}")
        # 标记为中止，并写上原因。
        prepare_abort(req, error_msg, status_code=HTTPStatus.BAD_REQUEST)
        # 结束它，并把结果发出去。
        self.request_retirer.retire_unadmitted(req)

    def _set_or_validate_priority(self, req: Req) -> bool:
        """Set the default priority value, or abort the request based on the
        priority scheduling mode."""
        if self.enable_priority_scheduling and req.priority is None:
            if self.schedule_low_priority_values_first:
                req.priority = sys.maxsize
            else:
                req.priority = -sys.maxsize - 1
        elif (
            not self.enable_priority_scheduling
            and req.priority is not None
            and self.abort_on_priority_when_disabled
        ):
            self._abort_unavailable(
                req,
                message="Using priority is disabled for this server. Please send a new request without a priority.",
            )
            return False
        return True

    def _abort_unavailable(self, req: Req, *, message: str) -> None:
        self.request_retirer.abort(
            req,
            reason=FINISH_ABORT(message, HTTPStatus.SERVICE_UNAVAILABLE),
            finished_reason={
                "type": "abort",
                "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                "message": message,
            },
        )
        req.time_stats.trace_ctx.abort(abort_info={"reason": message})

    def _abort_uocr_doc_windows(
        self,
        reqs: List[Req],
        *,
        finished_reason: Optional[FinishReasonDict] = None,
    ) -> None:
        """Abort document windows held off the waiting queue."""
        for req in reqs:
            self.request_retirer.abort(req, finished_reason=finished_reason)

    def _abort_on_queued_limit(self, recv_req: Req) -> bool:
        """Abort an incoming or existing request if the waiting queue is full.
        Returns True if the incoming request is aborted."""
        if (
            self.max_queued_requests is None
            or len(self.waiting_queue) + 1 <= self.max_queued_requests
        ):
            return False

        if self.enable_priority_scheduling:
            # With priority scheduling, consider aboritng an existing request based on the priority.
            # direction = 1  => smaller number = higher priority; -1 => larger number = higher priority.
            # max(...) + (direction * priority, queue_time_start) picks the least-preferred request.
            # Tie: later queue_time_start (newer) is evicted first. Preempt only if strictly better.
            direction = 1 if self.schedule_low_priority_values_first else -1
            key_fn = lambda req: (
                direction * req.priority,
                req.time_stats.wait_queue_entry_time,
            )
            candidate_req = max(self.waiting_queue, key=key_fn)
            abort_existing_req = (
                direction * recv_req.priority < direction * candidate_req.priority
            )
            if abort_existing_req:
                self._abort_unavailable(
                    candidate_req,
                    message="The request is aborted by a higher priority request.",
                )
                # An evicted request sharing the incoming rid refuses it too.
                if candidate_req.rid != recv_req.rid:
                    return False

        # Reject the incoming request by default.
        self._abort_unavailable(recv_req, message="The request queue is full.")
        return True

    def _poll_timeout_aborts(self) -> List[AbortReq]:
        """Emit aborts only; every rank must drop the same requests in the
        same iteration, or the extend-vs-decode decision splits and the
        collectives hang.
        """
        aborts: List[AbortReq] = []

        if (timeout_s := envs.SGLANG_REQ_WAITING_TIMEOUT.get()) > 0:
            deadline = time.perf_counter() - timeout_s
            for req in self.waiting_queue:
                entry_time = req.time_stats.wait_queue_entry_time
                if 0 < entry_time < deadline:
                    aborts.append(
                        AbortReq(
                            rid=req.rid,
                            abort_message="Request waiting timeout reached.",
                            finished_reason={
                                "type": "abort",
                                "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                                "message": "Request waiting timeout reached.",
                            },
                        )
                    )

        if (timeout_s := envs.SGLANG_REQ_RUNNING_TIMEOUT.get()) > 0:
            deadline = time.perf_counter() - timeout_s
            inflight_batches = self._collect_inflight_batches()
            seen_rids = set()
            for batch in inflight_batches:
                if batch is None:
                    continue
                for req in batch.reqs:
                    # Polling must not re-emit an abort awaiting result processing.
                    if (
                        req.rid in seen_rids
                        or req.finished()
                        or req.to_finish is not None
                    ):
                        continue
                    seen_rids.add(req.rid)
                    if 0 < req.time_stats.forward_entry_time < deadline:
                        aborts.append(
                            AbortReq(
                                rid=req.rid,
                                abort_message="Request running timeout reached.",
                                finished_reason={
                                    "type": "abort",
                                    "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                                    "message": "Request running timeout reached.",
                                },
                            )
                        )

        return aborts

    def handle_embedding_request(
        self,
        recv_req: TokenizedEmbeddingReqInput,
        *,
        mm_input_error: Optional[str] = None,
    ):
        with ExitStack() as mm_cleanup:
            if isinstance(
                recv_req.mm_inputs, (MultimodalInputs, MultimodalProcessorOutput)
            ):
                for item in recv_req.mm_inputs.mm_items:
                    mm_cleanup.callback(item.release_transport_proxies)
            self._handle_embedding_request(
                recv_req, mm_cleanup, mm_input_error=mm_input_error
            )

    def _handle_embedding_request(
        self,
        recv_req: TokenizedEmbeddingReqInput,
        mm_cleanup: ExitStack,
        *,
        mm_input_error: Optional[str] = None,
    ):
        req = Req(
            recv_req.rid,
            recv_req.input_text,
            recv_req.input_ids,
            recv_req.sampling_params,
            positional_embed_overrides=recv_req.positional_embed_overrides,
            token_type_ids=recv_req.token_type_ids,
            routed_dp_rank=recv_req.routed_dp_rank,
            priority=recv_req.priority,
            dimensions=recv_req.dimensions,
            encoding_format=recv_req.encoding_format,
            lora_id=recv_req.lora_id,
            http_worker_ipc=recv_req.http_worker_ipc,
            time_stats=recv_req.time_stats,
            return_pooled_hidden_states=recv_req.return_pooled_hidden_states,
            multi_item_delimiter_indices=recv_req.multi_item_delimiter_indices,
            token_indices_to_pool=recv_req.token_indices_to_pool,
            decision_layout=recv_req.decision_layout,
        )
        req.tokenizer = self.tokenizer
        self._maybe_namespace_elastic_radix_cache(req)
        self._record_kv_event_lora_name(req, recv_req.lora_name)

        if mm_input_error is not None:
            req.set_finish_with_abort(
                mm_input_error,
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                err_type="InternalServerError",
            )
            self._add_request_to_queue(req)
            return

        # Handle multimodal inputs
        if recv_req.mm_inputs is not None:
            try:
                image_inputs = self._get_multimodal_inputs(recv_req.mm_inputs)
            except _MultimodalInputProcessingError as error:
                req.set_finish_with_abort(
                    str(error),
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                    err_type="InternalServerError",
                )
                self._add_request_to_queue(req)
                return
            # Expand a single image token into multiple dummy tokens for receiving image embeddings
            # The `pad_input_ids_func` is model-specific and may be None for
            # embedding models or models not requiring special padding.
            # If None, `req.origin_input_ids` is expected to be correctly populated already.
            if (
                not self._try_apply_padded_mm_input_ids(recv_req, req, image_inputs)
                and self.pad_input_ids_func
            ):
                req.origin_input_ids = duplicate_pad_mm_input_ids(
                    req.origin_input_ids, image_inputs, self.pad_input_ids_func
                )

            req.extend_image_inputs(image_inputs)
            mm_cleanup.pop_all()
            self._maybe_compute_mrope_positions(req)

            if len(req.origin_input_ids) >= self.max_req_input_len:
                req.set_finish_with_abort(
                    error_msg=(
                        "Multimodal prompt is too long after expanding multimodal tokens. "
                        f"After expanding {len(req.origin_input_ids_unpadded)=} => {len(req.origin_input_ids)} >= {self.max_req_input_len}."
                    )
                )
                self._add_request_to_queue(req)
                return

        # Validate prompts length
        error_msg = validate_input_length(
            req,
            self.max_req_input_len,
            get_serving().allow_auto_truncate,
        )
        if error_msg:
            self._add_request_to_queue(req)
            return

        # Copy more attributes
        req.logprob_start_len = -1
        self._add_request_to_queue(req)

    # 【干什么】处理一批向量请求。
    def handle_batch_embedding_request(
        self,
        # 一批分好词的请求。
        recv_req: BatchTokenizedEmbeddingReqInput,
    ):
        """Handle optimized batch embedding request."""
        logger.debug(
            f"Processing batch embedding request with {len(recv_req)} requests"
        )

        # 逐条处理。
        # Process each request in the batch
        for tokenized_req in recv_req:
            # 和单条请求走同一个函数。
            self.handle_embedding_request(tokenized_req)

    @property
    def chunked_req(self) -> Optional[Req]:
        """The request between two chunks of its prefill, or None."""
        return next(iter(self.chunked_reqs), None)

    def stash_chunked_request(self, req: Req):
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self.checkpoint_disagg_prefill(req)
        else:
            checkpoint_kv_cache(req, self.tree_cache)

    def process_pending_chunked_abort(self) -> None:
        """Abort an in-flight chunked-prefill request once it is safe to do so.

        ``abort_request`` only records the target in ``_pending_chunked_abort_req``
        (tearing it down mid-iteration is unsafe). Clearing ``chunked_req`` here at
        the top of the scheduling step stops the next chunk from launching; the
        chunk already launched is drained when its result is resolved. Under overlap
        the result lands a step later; its batch still names the request as its
        ``chunked_req``, so the batch-result processors skip the aborted chunk:
        ``process_batch_result_disagg_prefill`` via its ``is_aborted`` drop, and
        ``process_batch_result_prefill`` as a row no longer in the batch (the
        aborted req left the chunked slot, so it commits and streams nothing, and
        its logprob offset is still accounted).
        Mirrors ``handle_bootstrap_failure``.
        """
        req = self._pending_chunked_abort_req
        if req is None:
            return
        if self.chunked_req is not req:
            # Already past chunked prefill; the running-batch abort path handles
            # it. Drop the marker once the request is actually gone.
            if req.finished() or not req.kv.holds_kv:
                self._pending_chunked_abort_req = None
                return
            # The request moved to another scheduler queue after abort_request
            # deferred it, so retry against its current location.
            self._pending_chunked_abort_req = None
            self.abort_request(AbortReq(rid=req.rid))
            return

        reason = req.discard_output_reason or FINISH_ABORT("Aborted")
        prepare_abort(req, reason.message, reason.status_code)
        req.time_stats.trace_ctx.abort(abort_info={"reason": reason.message})
        req.clear_requested_finish()
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self.release_prefill_sender(req, abort_sender=True)
        # A client abort leaves the message to the tokenizer.
        self.request_retirer.abort(
            req, finished_reason=req.discard_output_reason and reason.to_json()
        )

        self._pending_chunked_abort_req = None
        logger.debug(f"Abort chunked prefill request. {req.rid=}")

    def _build_hisparse_decode_batch(self, reqs):
        """Build a ScheduleBatch for hisparse requests transitioning from staging to decode."""
        device = self.device

        batch = ScheduleBatch.init_new(
            reqs=reqs,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            model_config=self.model_config,
            enable_overlap=self.enable_overlap,
            spec_algorithm=self.spec_algorithm,
        )

        req_pool_indices = [r.kv.req_pool_idx for r in reqs]
        batch.req_pool_indices = async_h2d(
            req_pool_indices, dtype=torch.int64, device=device
        )
        batch.req_pool_indices_cpu = torch.tensor(req_pool_indices, dtype=torch.int64)
        seq_lens = [len(r.origin_input_ids) + len(r.output_ids) - 1 for r in reqs]
        batch.seq_lens = async_h2d(seq_lens, dtype=torch.int64, device=device)
        batch.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)
        batch.orig_seq_lens = async_h2d(seq_lens, dtype=torch.int32, device=device)
        batch.seq_lens_sum = sum(seq_lens)
        # Stash last token into relay; resolve_forward_inputs will gather.
        last_tokens = async_h2d(
            [r.output_ids[-1] for r in reqs], dtype=torch.int64, device=device
        )
        self.future_map.stash(
            batch.req_pool_indices, RelayPayload(bonus_tokens=last_tokens)
        )
        batch.input_ids = None

        if not batch.spec_algorithm.is_none():
            batch.spec_info = self.future_map.make_staged_spec_input(
                batch.req_pool_indices
            )

        if batch.return_logprob:
            batch.top_logprobs_nums = [r.logprob.top_logprobs_num for r in reqs]
            batch.token_ids_logprobs = [list(r.origin_input_ids) for r in reqs]

        batch.sampling_info = SamplingBatchInfo.from_schedule_batch(
            batch, self.model_config.vocab_size
        )
        # todo hisparse, maybe other info to contain for the new batch
        return batch

    def _process_hicache_events(
        self, should_retry_storage_prefetch: bool = True
    ) -> None:
        # The HiCache drain is consensus over one DP rank's attention TP and CP
        # ranks, not TP-wide; run it before rank-local decisions
        # (_should_defer_prefill) or ranks enter different collectives.
        if (
            self.enable_hierarchical_cache
            or get_memory().enable_flexkv
            or self.enable_unified_cache_external_linker
            or self.enable_lmcache
        ):
            self.tree_cache.check_hicache_events()
            if self.enable_hicache_storage and should_retry_storage_prefetch:
                self._process_storage_prefetch_retries()

    @scheduler_stage_method(SCHEDULER_STAGE_GET_NEXT_BATCH)
    def get_next_batch_to_run(
        self, running_batch: ScheduleBatch, last_batch: Optional[ScheduleBatch]
    ) -> NextBatchPlan:
        self.process_pending_chunked_abort()
        self._process_hicache_events()

        staged = []
        if self.dllm_config is not None:
            # Read before the merge below empties last_batch.
            staged = self.dllm_manager.staged_reqs(last_batch)

        # Merge the prefill batch into the running batch
        reqs_to_exclude = set(staged)
        for req in staged:
            self.finish_dllm_forward(req)

        if self.chunked_req is not None:
            # Move the chunked request out of the batch so that we can merge
            # only finished requests to running_batch.
            reqs_to_exclude.add(self.chunked_req)

            # A parked chunk (add_chunked_req found no budget) leaves extend_end
            # at prefix_len: it computed no new KV, so nothing to stash.
            if self.chunked_req.extend_end > self.chunked_req.prefix_len:
                self.stash_chunked_request(self.chunked_req)

        # HiSparse has its own prefill-to-decode transition; skip last_batch merge.
        if self.enable_hisparse:
            ready_reqs = self.hisparse_coordinator.move_ready_reqs(self.running_reqs)
            if len(ready_reqs) > 0:
                new_batch = self._build_hisparse_decode_batch(ready_reqs)
                if running_batch.is_empty():
                    running_batch = new_batch
                else:
                    running_batch.merge_batch(new_batch)
                running_batch.hisparse_coordinator = self.hisparse_coordinator
            # Reset batch_is_full so the scheduler can schedule more prefills.
            running_batch.batch_is_full = False

        if (
            not self.enable_hisparse
            and last_batch
            and last_batch.forward_mode.is_extend()
        ):
            if last_batch.chunked_req is not None:
                # In the context pipeline parallelism, after the last chunk, the current microbatch still track outdated chunked_req.
                # We need to discard it.
                reqs_to_exclude.add(last_batch.chunked_req)

            if self.dllm_config is not None and last_batch.reqs:
                reqs_to_exclude.update(last_batch.reqs)

            # Filter batch
            last_bs = last_batch.batch_size()
            last_batch.filter_batch(reqs_to_exclude=list(reqs_to_exclude))
            if last_batch.batch_size() < last_bs:
                running_batch.batch_is_full = False

            # Merge the new batch into the running batch. A running batch that
            # DP attention converted to extend is last_batch itself: filtered
            # in place above, nothing to merge.
            if not last_batch.is_empty() and last_batch is not running_batch:
                # Its prefills start running at the merge; its mixed decode rows
                # are running already.
                move(
                    [req for req in last_batch.reqs if req not in self.running_reqs],
                    self.running_reqs,
                )
                if running_batch.is_empty():
                    running_batch = last_batch
                else:
                    # Merge running_batch with prefill batch
                    running_batch.merge_batch(last_batch)

        # Every step, not only after a merge: overlap merges a prefill's requests
        # before its result finishes them, and update_running_batch may never run.
        running_bs = running_batch.batch_size()
        running_batch.filter_batch()
        if running_batch.batch_size() < running_bs:
            running_batch.batch_is_full = False

        if self.dllm_config is not None:
            new_batch = self.get_new_batch_dllm(running_batch, staged)
        elif self._should_defer_prefill(running_batch):
            new_batch = None
            self._negotiate_prefill_delayer_while_deferring()
        else:
            prefill_plan = self.get_new_batch_prefill(running_batch)
            new_batch = prefill_plan.batch_to_run
            running_batch = prefill_plan.running_batch

        need_mlp_sync = self.require_mlp_sync

        if (
            need_mlp_sync
            and (
                not self.spec_algorithm.is_none()
                or is_deepseek_v4(self.model_config.hf_config)
            )
            and not envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get()
        ):
            # NOTE: This branch makes sure prefill and decode batches will not be mixed when spec and dp-attn is enabled.
            # Before merging the new batch into running batch:
            # 1. All new batches are none -> need_mlp_sync remains true (sync is needed for decode batch).
            # 2. All new batches are some (prefill / idle) -> we do not need prepare mlp sync one more time.
            new_batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(new_batch)
            need_mlp_sync = new_batch is None

        if new_batch is not None:
            # Run prefill first if possible
            ret = new_batch
        else:
            # Run decode (skip for prefill-only batches)
            if not running_batch.is_empty() and not running_batch.is_prefill_only:
                decode_batch = self.update_running_batch(running_batch)
                ret = (
                    decode_batch
                    if decode_batch is not None and not decode_batch.is_empty()
                    else None
                )
            else:
                ret = None

        # Handle DP attention and log stats
        ret = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(
            ret, need_sync=need_mlp_sync
        )
        # Decode->extend conversion keeps a heterogeneous dp step replayable.
        # A converted running batch stays the running batch; next step it comes
        # back as last_batch and is filtered in place, not merged with itself.
        ret = self.dp_attn_adapter.maybe_convert_decode_to_extend(ret)
        self._arm_prefill_decode_interval(ret)

        # Handle ngram embedding
        ret = self.ngram_embedding_manager.prepare_for_forward(
            ret, chunked_req=self.chunked_req
        )

        if ret:
            set_schedule_time_batch(ret)

        return NextBatchPlan(batch_to_run=ret, running_batch=running_batch)

    def get_num_allocatable_reqs(
        self,
        running_bs: int,
        beam_width: Optional[int] = None,
        running_batch: Optional[ScheduleBatch] = None,
        num_held_rows: int = 0,
        admitted_reqs: Sequence[Req] = (),
    ) -> int:
        pp_budget = get_parallel().pp_max_micro_batch_size - running_bs
        # Rows the counted requests may occupy: the free rows, plus the rows that
        # counted requests already hold (a continuing chunk, a session borrow),
        # minus the rows promised to beam members, both of running groups and of
        # leaders already admitted to the prefill being built.
        active_batch = running_batch or self.running_batch
        row_budget = max(
            self.req_to_token_pool.available_size()
            + num_held_rows
            - self.beam_coordinator.pending_member_rows(active_batch)
            - self.beam_coordinator.pending_member_rows_of(admitted_reqs),
            0,
        )
        res = min(pp_budget, row_budget)
        if beam_width is not None:
            # A beam candidate owns beam_width rows once decoding.
            res = min(res, row_budget // beam_width)

        return res

    def get_new_batch_prefill(self, running_batch: ScheduleBatch) -> NextBatchPlan:
        prefill_delayer_single_pass = None
        if self.prefill_delayer:
            # Get max usage across all pools for prefill delay decision
            max_pool_usage = (
                self.pool_stats_observer.get_pool_stats().get_max_pool_usage()
            )
            prefill_delayer_single_pass = PrefillDelayerSinglePassExecutor(
                self.prefill_delayer, token_usage=max_pool_usage
            )

        ret, running_batch = self._get_new_batch_prefill_raw(
            prefill_delayer_single_pass=prefill_delayer_single_pass,
            running_batch=running_batch,
        )

        if self.prefill_delayer:
            observed_prefill_bs = prefill_delayer_single_pass.finalize(
                actual_prefill_bs=ret.batch_size() if ret is not None else 0
            )
            if observed_prefill_bs > 0:
                self.max_prefill_bs = self.prefill_bs_tracker.observe_attempt(
                    observed_prefill_bs
                )

        return NextBatchPlan(batch_to_run=ret, running_batch=running_batch)

    def _maybe_log_schedule_decision(
        self,
        *,
        can_run_list: List[Req],
        running_batch: ScheduleBatch,
        adder: PrefillAdder,
    ) -> None:
        if not self.log_schedule_decisions:
            return
        if get_parallel().attn_tp_rank != 0 or get_parallel().attn_cp_rank != 0:
            return
        # KV budget this pass saw: free now plus what eviction could reclaim.
        pool_stats = self.pool_stats_observer.get_pool_stats()
        counters = (
            len(self.waiting_queue),
            len(running_batch.reqs),
            len(adder.preempt_list),
            pool_stats.full_available_size,
            pool_stats.full_evictable_size,
        )
        if not can_run_list:
            # A blocked queue retries every iteration; log only state changes.
            if counters == self._last_empty_schedule_decision:
                return
            self._last_empty_schedule_decision = counters
        else:
            self._last_empty_schedule_decision = None

        picked_rids = [req.rid for req in can_run_list[:_MAX_LOGGED_RIDS]]
        num_hidden = len(can_run_list) - len(picked_rids)
        more = f" (+{num_hidden} more)" if num_hidden > 0 else ""
        num_left, num_running, num_preempted, kv_free, kv_evictable = counters
        logger.info(
            f"Schedule prefill: #picked={len(can_run_list)}, "
            f"#left-in-queue={num_left}, "
            f"#running={num_running}, "
            f"#preempted={num_preempted}, "
            f"kv-free-tokens={kv_free}, "
            f"kv-evictable-tokens={kv_evictable}, "
            f"picked-rids={picked_rids}{more}"
        )

    def _drop_unadmitted_match(self, req: Req) -> None:
        """Undo what the prefix match staged for a request this pass does not admit."""
        # init_next_round_input() may stage deferred Mamba COW/clear metadata,
        # and take a state slot a session does not own.
        req.kv.mamba_cow_src_index = None
        req.kv.mamba_needs_clear = False
        if req.kv.holds_mamba and req.session is None:
            kv_storage_of(
                self.req_to_token_pool, self.token_to_kv_pool_allocator
            ).release_state_slot(req)

    def _get_new_batch_prefill_raw(
        self,
        prefill_delayer_single_pass: Optional[PrefillDelayerSinglePassExecutor],
        running_batch: ScheduleBatch,
    ) -> Tuple[Optional[ScheduleBatch], ScheduleBatch]:
        # Check if the grammar is ready in the grammar queue
        if self.grammar_manager.has_waiting_grammars():
            ready_grammar_requests = self.grammar_manager.get_ready_grammar_requests()
            for req in ready_grammar_requests:
                self._add_request_to_queue(req)

        if self.enable_priority_preemption or self.is_hybrid_swa:
            # Reset batch_is_full to try preemption with a prefill adder.
            running_batch.batch_is_full = False
        if running_batch.is_empty():
            # An empty batch has no request left to leave, and only a leaving
            # request clears the flag elsewhere, so admission would stay shut.
            running_batch.batch_is_full = False

        if (
            running_batch.batch_is_full or len(self.waiting_queue) == 0
        ) and self.chunked_req is None:
            return None, running_batch

        running_bs = len(running_batch.reqs)
        # Skipped during a chunked prefill: that pass must proceed regardless.
        if (
            self.min_free_slots_delayer is not None
            and self.chunked_req is None
            and self.min_free_slots_delayer.should_delay(
                running_bs=running_bs,
                num_allocatable_reqs=self.get_num_allocatable_reqs(
                    running_bs, running_batch=running_batch
                ),
            )
        ):
            return None, running_batch

        num_allocatable_reqs = self.get_num_allocatable_reqs(
            running_bs, running_batch=running_batch
        )
        if running_bs == 0 and self.chunked_req is None and num_allocatable_reqs <= 0:
            if self.get_prefill_adder_class().release_request_slot(
                self.tree_cache, self.waiting_queue
            ):
                num_allocatable_reqs = self.get_num_allocatable_reqs(
                    running_bs, running_batch=running_batch
                )

        # A chunked request skips this check: it keeps its req_to_token row across
        # chunks, and under PP it (or a dllm request) may finish in another
        # microbatch, so holding it back here would leak its memory.
        if (
            num_allocatable_reqs <= 0
            and self.chunked_req is None
            and not self.enable_priority_preemption
        ):
            running_batch.batch_is_full = True
            return None, running_batch

        # After the early returns, so a full-batch pass does not scan the queue.
        self._ack_waiting_health_checks()
        # Get priority queue
        self.policy.poll_storage_prefetches(self.waiting_queue)
        self.waiting_queue.reorder(
            self.policy.calc_priority(
                self.waiting_queue,
                running_batch,
                processed_tokens=self.processed_tokens_counter,
                bootstrap_queue=(
                    self.disagg_prefill_bootstrap_queue.queue
                    if self.disagg_prefill_bootstrap_queue is not None
                    else []
                ),
            )
        )

        if TEST_RETRACT and running_bs > TEST_RETRACT_NO_PREFILL_BS:
            # If we are testing retraction and the running batch size exceeds
            # TEST_RETRACT_NO_PREFILL_BS, we skip the prefill to keep the requests
            # in the waiting queue.
            return None, running_batch

        # Determine chunked_prefill_size for this batch
        chunked_prefill_size = self.chunked_prefill_size
        if self.chunked_req is not None and self.dynamic_chunk_sizer is not None:
            history_len = self.chunked_req.prefix_len
            dynamic_size = self.dynamic_chunk_sizer.predict(history_len)
            if dynamic_size is not None:
                chunked_prefill_size = dynamic_size

        # Prefill policy
        # Get BLOCK_M from the backend for tile-budget admission logic
        attn_backend = self.tp_worker.model_runner.attn_backend
        if hasattr(attn_backend, "extend_attention_block_m"):
            prefill_tile_block_m = attn_backend.extend_attention_block_m
        else:
            prefill_tile_block_m = 64  # Fallback for non-Triton backends

        adder = self.get_prefill_adder_class()(
            self.page_size,
            self.tree_cache,
            self.token_to_kv_pool_allocator,
            running_batch,
            self.new_token_ratio_tracker.current,
            self.max_prefill_tokens,
            chunked_prefill_size,
            running_bs if self.is_mixed_chunk else 0,
            self.priority_scheduling_preemption_threshold,
            max_prefill_bs=int(self.max_prefill_bs),
            max_running_requests=self.max_running_requests,
            prefill_max_requests=get_schedule().prefill_max_requests,
            prefill_delayer_single_pass=prefill_delayer_single_pass,
            dllm_config=self.dllm_config,
            waiting_queue_len=len(self.waiting_queue),
            prefill_tile_block_m=prefill_tile_block_m,
            request_retirer=self.request_retirer,
            kv_awaiting_transfer=bool(self.disagg_prefill_transfer_queue),
        )

        # The request between two chunks: in chunked_reqs, not in waiting_queue.
        resumed_req = self.chunked_req
        if resumed_req is not None:
            resumed_req.init_next_round_input()
            adder.chunked_req_limit = self.policy.shortest_prefill_chunk_limit(
                resumed_req,
                self.waiting_queue,
                adder.rem_chunk_tokens or 0,
                self.page_size,
                processed_tokens=self.processed_tokens_counter,
            )
            if adder.add_chunked_req(resumed_req) is None:
                # Its last chunk is in this batch.
                move([resumed_req], self.prefill_launched_reqs)

        if self.enable_lora:
            running_reqs = running_batch.reqs
            if get_parallel().pp_size > 1:
                running_reqs = [*running_reqs, *self._get_all_pp_reqs()]
            running_loras = {req.lora_id for req in running_reqs if not req.finished()}

            # Account for LoRAs that are already loaded in the adder, such as chunked requests
            running_loras.update(req.lora_id for req in adder.can_run_list)

            if self.lora_drainer:
                lora_manager = self.tp_worker.model_runner.lora_manager
                self.lora_drainer.update_draining_state(
                    self.waiting_queue,
                    [*running_reqs, *adder.can_run_list],
                    pinned_loras=(
                        {
                            uid
                            for uid, ref in lora_manager.lora_refs.items()
                            if ref.pinned
                        }
                        if lora_manager.num_pinned_loras
                        else None
                    ),
                )

        mamba_allocator = self.token_to_kv_pool_allocator.state_slots
        if mamba_allocator is not None:
            mamba_allocator.alloc_group_begin(len(self.waiting_queue))
        buffer_pipeline = self.tree_cache.buffer_pipeline
        # A parked chunk found no budget in this pass: admit no one ahead of it,
        # so no batch carries a chunked request it does not run.
        chunk_parked = (
            self.chunked_req is not None and self.chunked_req not in adder.can_run_list
        )
        # Requests no memory will ever come back for; aborted after the loop.
        unschedulable: List[Req] = []
        # Get requests from the waiting queue to a new prefill batch
        bounded_active = self.policy._bounded_active
        candidates = (
            self.policy.admission_candidates(self.waiting_queue)
            if bounded_active
            else self.waiting_queue
        )
        for req in candidates:
            if bounded_active and not self.policy.allows_admission(req):
                break
            # A spent pass budget admits no one, even before the first
            # candidate: the resumed chunk or mixed decode rows can spend it.
            if chunk_parked or adder.budget_state() == AddReqResult.OTHER:
                break
            if self.enable_lora and not self.can_schedule_lora_req(req, running_loras):
                if bounded_active:
                    self.policy.mark_admission_skipped(req)
                continue

            # A forward batch runs one pooling mode, so setwise readout requests
            # (token_indices_to_pool) cannot share a batch with last-token ones.
            # Admit only the first request's mode; the other stays queued.
            if adder.can_run_list and (
                (req.token_indices_to_pool is not None)
                != (adder.can_run_list[0].token_indices_to_pool is not None)
            ):
                if bounded_active:
                    self.policy.mark_admission_skipped(req)
                continue

            running_bs = len(running_batch.reqs)
            candidate_beam_width = (
                req.beam_group.beam_width if req.beam_group is not None else None
            )
            num_held_rows = sum(r.kv.holds_kv for r in adder.can_run_list)
            if len(adder.can_run_list) >= self.get_num_allocatable_reqs(
                running_bs,
                candidate_beam_width,
                running_batch=running_batch,
                num_held_rows=num_held_rows,
                admitted_reqs=adder.can_run_list,
            ):
                running_batch.batch_is_full = True

            if running_batch.batch_is_full:
                if not self.enable_priority_preemption or not adder.preempt_to_schedule(
                    req
                ):
                    break

            if (
                self.enable_hicache_storage
                or self.enable_lmcache
                or self.enable_unified_cache_external_linker
            ):
                prefetch_done = self.tree_cache.check_prefetch_progress(
                    req.cache_request_handle
                )
                req.time_stats.observe_storage_prefetch_ready(prefetch_done)
                if not prefetch_done:
                    # skip staging requests that are ongoing prefetch
                    if bounded_active:
                        self.policy.mark_admission_skipped(req)
                    continue
                # Pop the L3-loaded span. Unified cache exposes its absolute
                # start so cache-mode L2/L3 attribution survives L3-tail eviction.
                loaded_tokens, loaded_start = self.tree_cache.pop_prefetch_loaded_span(
                    req.cache_request_handle
                )
                if loaded_tokens > 0:
                    req.storage_hit_length = loaded_tokens
                    req.storage_hit_start = loaded_start
                    # Cache-mode host memory is a resident L2 tier. Buffer mode
                    # marks the staged span below once it is surfaced.
                    req.host_hit_is_storage = False

            # On a shared memory the match takes no state slot: admission prices
            # it, and the slot is bound with the row. A request this pass leaves
            # queued drops the copy its match staged.
            defer_cow_slot = shares_memory(self.token_to_kv_pool_allocator)
            req.init_next_round_input(self.tree_cache, defer_cow_slot=defer_cow_slot)
            if adder.should_defer(req):
                if defer_cow_slot:
                    self._drop_unadmitted_match(req)
                break
            if self.enable_hicache_storage and (
                self._prefetch_after_device_hit_loss(req)
            ):
                if defer_cow_slot:
                    self._drop_unadmitted_match(req)
                if bounded_active:
                    self.policy.mark_admission_skipped(req)
                continue
            if self.enable_hicache_storage and buffer_pipeline is not None:
                staging_ready = buffer_pipeline.prepare_staged_prefetch(req)
                req.time_stats.observe_storage_staging_ready(staging_ready)
                if not staging_ready:
                    if defer_cow_slot:
                        self._drop_unadmitted_match(req)
                    if bounded_active:
                        self.policy.mark_admission_skipped(req)
                    continue
            res = adder.add_one_req(
                req,
                has_chunked_req=(self.chunked_req is not None),
                truncation_align_size=self.truncation_align_size,
            )

            if self.enable_lora:
                running_loras.add(req.lora_id)

            if res != AddReqResult.CONTINUE:
                if res == AddReqResult.NO_TOKEN:
                    running_batch.batch_is_full = adder.batch_is_full_after_rejection(
                        req
                    )
                # revert matched mamba idx to avoid memory leak, if req is not added.
                # Only free if the slot was freshly allocated in this batch (not
                # pre-existing from a session). Session-held slots have their own
                # lifecycle and freeing them here causes double-free.
                added = len(adder.can_run_list) > 0 and req is adder.can_run_list[-1]
                if not added:
                    self._drop_unadmitted_match(req)
                if res == AddReqResult.UNSCHEDULABLE and not added:
                    # Nothing holding memory will give it back: waiting would
                    # keep the request queued forever.
                    unschedulable.append(req)
                    continue
                break

        for req in unschedulable:
            if self.disaggregation_mode == DisaggregationMode.PREFILL:
                # As a queued abort: the sender goes before the KV it reads.
                self.release_prefill_sender(req, abort_sender=True)
            self._abort_unavailable(
                req,
                message=(
                    "The request cannot be scheduled: it fits the KV memory "
                    "pool only once memory held elsewhere is freed, and "
                    "nothing that holds memory will free it."
                ),
            )

        if mamba_allocator is not None:
            mamba_allocator.alloc_group_end()

        # Update waiting queue
        can_run_list: List[Req] = adder.can_run_list
        if len(can_run_list) == 0:
            # Preemption already released these requests; requeue them even
            # though the request they made room for was not admitted.
            for req in adder.preempt_list:
                self._add_request_to_queue(req)
            # Empty passes are the key signal for head-of-line blocking.
            self._maybe_log_schedule_decision(
                can_run_list=can_run_list, running_batch=running_batch, adder=adder
            )
            return None, running_batch

        can_run_set = set(can_run_list)
        retries = self.tree_cache.storage_prefetch_retries
        if self.enable_hicache_storage and retries is not None:
            for req in can_run_list:
                retries.cancel(req.rid)
        # Every other request of the batch comes from the waiting queue.
        admitted = [req for req in can_run_list if req is not resumed_req]
        self.invariant_checker.check_admitted(admitted)
        new_chunked_req = adder.new_chunked_req
        if new_chunked_req is not None:
            # Update chunked prefill
            assert self.chunked_req is None
            move([new_chunked_req], self.chunked_reqs)
        move(
            [req for req in admitted if req is not new_chunked_req],
            self.prefill_launched_reqs,
        )
        if adder.preempt_list:
            for req in adder.preempt_list:
                self._add_request_to_queue(req)

        # After the re-queue, so #left-in-queue is what the next pass sees.
        self._maybe_log_schedule_decision(
            can_run_list=can_run_list, running_batch=running_batch, adder=adder
        )

        set_time_batch(can_run_list, "set_forward_entry_time")

        # Create a new batch
        new_batch = ScheduleBatch.init_new(
            can_run_list,
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            self.tree_cache,
            self.model_config,
            self.enable_overlap,
            self.spec_algorithm,
            chunked_req=self.chunked_req,
        )

        # A parked chunked request runs no chunk in this batch.
        new_batch.contains_last_prefill_chunk = len(can_run_list) != int(
            self.chunked_req in can_run_set
        )
        new_batch.hisparse_coordinator = self.hisparse_coordinator

        if self.enable_hierarchical_cache or self.enable_unified_cache_external_linker:
            # todo (zhiqiang): disable cuda graph execution if hicache loading triggered
            new_batch.hicache_consumer_index = (
                self.tree_cache.ready_to_load_host_cache()
            )

        new_batch.prepare_for_extend()

        if self.tp_worker.model_runner.prefill_aware_swa:
            for req in can_run_list:
                req.kv.shield_window_prefill(req.extend_end)

        # Record prefill stats for logging after forward.
        new_batch.prefill_stats = PrefillStats.from_adder(
            adder,
            running_batch.reqs,
            self.enable_priority_scheduling,
            num_pending_tokens=self.load_inquirer._get_num_pending_tokens(
                chunk_deduct=(
                    self.chunked_req.extend_len if self.chunked_req is not None else 0
                ),
            ),
        )

        # Mixed-style chunked prefill
        if (
            self.is_mixed_chunk
            and not running_batch.is_empty()
            and not (new_batch.return_logprob or running_batch.return_logprob)
            # mix_with_running cats input_ids but not input_embeds — shapes would mismatch
            and new_batch.input_embeds is None
            # Beam member rows are not supported inside a mixed extend batch.
            and all(r.beam_group is None for r in running_batch.reqs)
        ):
            # TODO (lianmin): support return_logprob + mixed chunked prefill
            finishing_reqs = self._reqs_finishing_inflight(running_batch)
            running_batch.filter_batch(reqs_to_exclude=finishing_reqs)
            if finishing_reqs:
                running_batch.batch_is_full = False
            # The prefill admitted above may leave no KV room for the decode
            # rows. They then sit out this step and decode on the next decode
            # step, which fits them; a mixed step does not retract them.
            if not running_batch.is_empty() and running_batch.check_decode_mem():
                running_batch.prepare_for_decode()
                new_batch.mix_with_running(running_batch)
                new_batch.decoding_reqs = running_batch.reqs
                if not self.enable_overlap and not self.spec_algorithm.is_none():
                    # Non-overlap spec never writes the relay; stash the
                    # tails' pending tokens for the mixed input resolve.
                    last_tokens = async_h2d(
                        [r.output_ids[-1] for r in running_batch.reqs],
                        dtype=torch.int64,
                        device=self.device,
                    )
                    self.future_map.stash_bonus_tokens(
                        running_batch.req_pool_indices, last_tokens
                    )
                running_batch = ScheduleBatch(
                    reqs=[], batch_is_full=running_batch.batch_is_full
                )
        else:
            new_batch.decoding_reqs = None

        return new_batch, running_batch

    def can_schedule_lora_req(
        self, req: Req, running_loras: set[Optional[str]]
    ) -> bool:
        """
        Check if a LoRA request can be scheduled.

        This method checks two conditions:
        1. The drainer allows scheduling (based on draining state)
        2. The LoRA adapter can be loaded (either already running or can be added)
        """
        if self.lora_drainer and not self.lora_drainer.can_schedule(req):
            return False

        if req.lora_id in running_loras:
            return True

        if self.enable_lora_overlap_loading:
            # For overlapping loading of LoRA weights with computation, we will load each
            # adapter one at a time, as opposed to loading them in one batch
            return self.lora_overlap_loader.try_overlap_load_lora(
                req.lora_id, running_loras
            )
        else:
            new_lora_set = {req.lora_id} | running_loras
            return self.tp_worker.model_runner.lora_manager.validate_lora_batch(
                new_lora_set
            )

    def _get_all_pp_reqs(self) -> List[Req]:
        return [
            req
            for batch in (*self.running_mbs, *self.mbs)
            if batch is not None
            for req in batch.reqs
            if not req.finished()
        ]

    def request_lists(self) -> Dict[ListKind, ReqList]:
        """The lists that hold the live requests, by kind. A request is in at
        most one."""
        lists = {
            ListKind.WAITING: self.waiting_queue,
            ListKind.GRAMMAR: self.grammar_manager.grammar_queue,
            ListKind.CHUNKED: self.chunked_reqs,
            ListKind.PREFILL_LAUNCHED: self.prefill_launched_reqs,
            ListKind.DECODING: self.running_reqs,
        }
        # Read at call time: a PD role switch rebuilds the PD queues.
        if self.disagg_prefill_bootstrap_queue is not None:
            lists[ListKind.PD_BOOTSTRAP] = self.disagg_prefill_bootstrap_queue.queue
        lists[ListKind.PD_SENDING] = self.disagg_prefill_transfer_queue
        if self.dllm_config is not None:
            # It also holds the requests the current round runs.
            lists[ListKind.DLLM] = self.dllm_manager.waiting_queue
        components = (
            self.disagg_decode_prealloc_queue,
            self.disagg_decode_transfer_queue,
            self.hisparse_coordinator,
            self.uocr_runtime,
            self.deferred_responses,
            self.decode_offload_manager,
        )
        for component in components:
            if component is None:
                continue
            component_lists = component.request_lists()
            assert lists.keys().isdisjoint(component_lists), sorted(
                lists.keys() & component_lists.keys()
            )
            lists.update(component_lists)
        return lists

    def still_in_batch(self, req: Req) -> bool:
        """Whether `req` is still in the batch: in running, prefill_launched or
        chunked. A step's result commits only on the rows still in the batch; a
        request that left (finished, retracted, aborted) since the step launched is
        skipped."""
        return (
            req in self.running_reqs
            or req in self.prefill_launched_reqs
            or req in self.chunked_reqs
        )

    def _on_step_launch(self, batch: ScheduleBatch) -> Optional[ForwardLaunch]:
        """The bookkeeping of every step launch, before its forward is issued.
        Returns the unified pool's launch record, which the step's result
        carries to `_on_step_processed`."""
        self.metrics_reporter.record_scheduler_active(time.monotonic_ns())
        self.forward_ct += 1
        batch.forward_iter = self.forward_ct
        batch.launch_ts = time.monotonic()
        batch.after_idle_gap = self._sched_idled
        self._sched_idled = False

        # Accumulate the prefill-token counter used for HRRN and shortest-prefill-first aging.
        # A batch reused for decode keeps its stale extend_num_tokens, so count extend batches only.
        if batch.forward_mode.is_extend() and batch.extend_num_tokens:
            self.processed_tokens_counter += batch.extend_num_tokens

        if self.scripted_scheduler_hook is not None:
            self.scripted_scheduler_hook.on_run_batch(batch)

        # Whether to run the profiler; a capture it starts here covers this step.
        self.profiler_manager._profile_batch_predicate(batch)
        batch.add_inflight_step()
        # A pool that hands freed pages out from the schedule stream keeps the
        # pages freed while this step's forward runs pending until processed.
        forward_steps = forward_steps_of(
            getattr(self, "token_to_kv_pool_allocator", None)
        )
        launch = None if forward_steps is None else forward_steps.forward_launched()
        self.invariant_checker.run(CheckPhase.LAUNCH, batch)
        return launch

    def _on_step_forward_recorded(self, forward_done) -> bool:
        """The launched step's forward is enqueued and ``forward_done`` records
        its end; pages freed from now on wait for it. Returns whether the pool
        keeps them pending on it."""
        forward_steps = forward_steps_of(
            getattr(self, "token_to_kv_pool_allocator", None)
        )
        if forward_steps is None:
            return False
        forward_steps.forward_recorded(forward_done)
        return True

    def _on_step_processed(
        self,
        batch: ScheduleBatch,
        result: Optional[Union[GenerationBatchResult, EmbeddingBatchResult]],
    ) -> None:
        """The bookkeeping of every step once its result is processed."""
        self.invariant_checker.run(CheckPhase.RESULT, batch)
        batch.drop_inflight_step()
        # The pages freed while the forward ran join the free lists. Every
        # result processor has already synchronized an event recorded behind
        # the step's `forward_done`: its `copy_done`, or on a pipeline stage its
        # `d2h_event` (see `_pp_result_done_event`).
        forward_steps = forward_steps_of(
            getattr(self, "token_to_kv_pool_allocator", None)
        )
        if forward_steps is not None:
            forward_steps.forward_processed(getattr(result, "forward_launch", None))

    def _reqs_finishing_inflight(self, batch: ScheduleBatch) -> List[Req]:
        """Requests whose step in flight commits their last output by length."""
        if not self.enable_skip_finishing_decode:
            return []
        return [
            req
            for req in batch.reqs
            if req.inflight_steps > 0
            and req.beam_group is None
            and req.next_output_finishes_by_length()
        ]

    def update_running_batch(self, batch: ScheduleBatch) -> Optional[ScheduleBatch]:
        """Update the running decoding batch in place; None skips decode this step."""
        initial_bs = batch.batch_size()

        finishing_reqs = self._reqs_finishing_inflight(batch)
        batch.filter_batch(reqs_to_exclude=finishing_reqs)
        if batch.is_empty():
            batch.batch_is_full = False
            return batch

        if self.uocr_runtime is not None:
            # Retained document windows yield to running requests before retraction.
            self.uocr_runtime.free_for_decode(batch)
        kv_full_retract_flag = not batch.check_decode_mem()
        if kv_full_retract_flag and finishing_reqs:
            # The queued result frees the finishing requests' KV at the end of
            # this step; decode the rest next step instead of retracting them.
            batch.batch_is_full = False
            return None

        # Check if decode out of memory
        if kv_full_retract_flag or (
            TEST_RETRACT and self.forward_ct % TEST_RETRACT_INTERVAL == 0
        ):
            if self.decode_offload_manager is not None:
                # Pending offload copies may still read the device KV that retraction frees.
                self.decode_offload_manager.drain_before_retraction()
            old_available_tokens = self.token_to_kv_pool_allocator.available_size()
            old_ratio = self.new_token_ratio_tracker.current
            mamba_allocator = self.tree_cache.token_to_kv_pool_allocator.state_slots
            old_mamba_available = (
                mamba_allocator.available_size()
                if mamba_allocator is not None
                else None
            )
            retracted_reqs, new_token_ratio, reqs_to_abort = batch.retract_decode(
                self.request_retirer
            )
            new_available_tokens = self.token_to_kv_pool_allocator.available_size()
            new_token_gained = new_available_tokens - old_available_tokens
            mamba_num_gained = (
                mamba_allocator.available_size() - old_mamba_available
                if mamba_allocator is not None
                else None
            )

            self.metrics_reporter.num_retracted_reqs = len(retracted_reqs)
            if self.metrics_reporter.enable_metrics and len(retracted_reqs) > 0:
                self.metrics_reporter.metrics_collector.increment_retracted_reqs(
                    num_retracted_reqs=len(retracted_reqs),
                    num_retracted_input_tokens=sum(
                        len(r.origin_input_ids) for r in retracted_reqs
                    ),
                    num_retracted_output_tokens=sum(
                        len(r.output_ids) for r in retracted_reqs
                    ),
                )
            self.new_token_ratio_tracker.current = new_token_ratio
            for req in reqs_to_abort:
                # retract_decode recorded the reason and freed any member rows.
                self.request_retirer.abort_retracted(req, reason=req.to_finish)

            msg_prefix = (
                "KV cache pool is full. Retract requests. "
                if kv_full_retract_flag
                else "Testing retraction. "
            )
            msg_details = f"#retracted_reqs: {len(retracted_reqs)}, #new_tokens_gained: {new_token_gained}"
            if mamba_num_gained is not None:
                msg_details += f", #mamba_num_gained: {mamba_num_gained}"
            if kv_full_retract_flag:
                msg_details += (
                    f", #new_token_ratio: {old_ratio:.4f} -> {new_token_ratio:.4f}"
                )
            logger.warning(msg_prefix + msg_details)

            for req in retracted_reqs:
                self._add_request_to_queue(req, is_retracted=True)
        else:
            self.new_token_ratio_tracker.decay_step()

        if batch.batch_size() < initial_bs:
            batch.batch_is_full = False

        if batch.is_empty():
            return batch

        # Update batch tensors
        batch.prepare_for_decode()
        return batch

    def record_batch_in_overlap(self, batch: ScheduleBatch):
        # FIXME(lsyin): hacky way to keep a reference to avoid GPU tensors being freed by torch GC
        # NOTE: More Reliable: record all tensors into the forward stream
        # NOTE: - for all future tensors, we shall always read from future map
        #       - for all non-future tensors (produced only by schedule stream),
        #       we shall keep its reference not being release during all the forwarding pass
        # Snapshot all fields: spec V2 rebinds seq_lens / spec_info mid-forward.
        attr_snapshot = [
            getattr(batch, f.name, None) for f in dataclasses.fields(batch)
        ]
        self.batch_record_ct = (self.batch_record_ct + 1) % 2
        retired = self.batch_record_buf[self.batch_record_ct]
        # List (not tuple) so that workers can register additional refs via
        # GenerationBatchResult.extra_keep_alive_refs after forward returns.
        self.batch_record_buf[self.batch_record_ct] = [batch, attr_snapshot]
        if (
            retired is not None
            and self.uocr_runtime is not None
            and self.uocr_runtime.overlap_release is not None
        ):
            # Dropping the last refs can free large multimodal tensors; do it off-thread.
            self.uocr_runtime.overlap_release.defer(retired)

    @contextmanager
    def _forward_isolation(self, batch: ScheduleBatch, *, overlap: bool):
        """Make SB transactional across one forward (overlap and non-overlap).

        1. Snapshot SB fields so V2's mid-forward mutations (forward_mode /
           input_ids / seq_lens / spec_info / ...) can be undone. V1 / non-spec
           only need sampling_info restored - V1 carries spec_info forward as
           next-iter draft input.
        2. Substitute sampling_info with a forward-only copy (orchestrator=None,
           shares the pre-accumulated penalty buffer) so V2's multiple init_new
           calls don't double-accumulate penalties.
        3. (overlap=True only) Pin (batch, snapshot) into batch_record_buf
           for 2 iters so GPU tensors in the snapshot survive the caching
           allocator past the forward stream. Must run AFTER the sampling_info
           swap so the forward-only copy gets pinned. The non-overlap (sync) path
           runs on a single stream and doesn't allocate batch_record_buf, so it
           passes overlap=False.
        """
        # 1. snapshot
        snapshot_v2_full = not batch.spec_algorithm.is_none()
        if snapshot_v2_full:
            field_names = (
                _SCHEDULE_BATCH_FIELD_NAMES
                if type(batch) is ScheduleBatch
                else tuple(f.name for f in dataclasses.fields(batch))
            )
            sched_snapshot = {name: getattr(batch, name) for name in field_names}
        else:
            sched_snapshot = None
        sched_sampling_info = batch.sampling_info

        # 2. sampling_info substitute
        if sched_sampling_info is not None:
            batch.sampling_info = sched_sampling_info.copy_for_forward()

        # 3. pin for 2-iter tensor lifetime (overlap path only)
        if overlap:
            self.record_batch_in_overlap(batch)

        try:
            yield
        finally:
            if snapshot_v2_full:
                for name, value in sched_snapshot.items():
                    setattr(batch, name, value)
            else:
                batch.sampling_info = sched_sampling_info

    def _record_unified_forward(
        self,
        *,
        batch: ScheduleBatch,
        stream,
        written_tokens: Optional[torch.Tensor],
    ):
        """Record a forward just launched on ``stream`` with the unified pool,
        so that no page move races it, and return the event that marks its end.

        The write set is gathered on the schedule stream, where compaction
        reads it. A speculative forward writes draft and verify slots past
        ``written_tokens`` and produces its tracking slots on another stream,
        so its token and state writes are recorded as unknown."""
        forward_done = self.device_module.Event()
        forward_done.record(stream=stream)
        writes_unknown = not batch.spec_algorithm.is_none()
        with self.device_module.stream(self.schedule_stream):
            kv_storage_of(
                self.req_to_token_pool, self.token_to_kv_pool_allocator
            ).record_forward(
                forward_done,
                written_tokens=written_tokens,
                token_writes_unknown=writes_unknown,
                req_pool_indices=batch.req_pool_indices,
                state_slots=(
                    ()
                    if writes_unknown
                    else (batch.mamba_track_indices, batch.mamba_cow_dst_indices)
                ),
                state_writes_unknown=writes_unknown,
            )
        self._on_step_forward_recorded(forward_done)
        return forward_done

    @scheduler_stage_method(SCHEDULER_STAGE_RUN_BATCH)
    def run_batch(
        self,
        batch: ScheduleBatch,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[GenerationBatchResult, EmbeddingBatchResult]:
        """Run a batch."""
        launch = self._on_step_launch(batch)

        if self.forward_sleep_time is not None:
            logger.info(f"Scheduler.run_batch sleep {self.forward_sleep_time}s")
            time.sleep(self.forward_sleep_time)

        # Place holder handling for pd-disagg decode event loop
        if batch.forward_mode.is_prebuilt():
            ret = self._run_batch_prebuilt(batch)
            # An inner idle batch ran as its own step: its result carries its
            # own launch.
            if ret.forward_launch is None:
                ret.forward_launch = launch
            return ret

        # PD prefill: early-send cached prefix KV, overlapping the suffix forward.
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            # A load-back submitted in this build may still be writing pages that a
            # later request matched as device prefix; don't early-send them (#44070).
            # Also skip early-send under overlap scheduling to avoid synchronous D2H
            # colliding with prior step in-flight collectives; regular chunk/final send
            # covers the full KV.
            load_pending = batch.hicache_consumer_index >= 0
            allow_send = not load_pending and not self.enable_overlap
            for req in batch.reqs:
                self.maybe_send_cached_prefix_chunk(req, allow_send=allow_send)

        # Run forward
        if self.is_generation:
            if self.enable_overlap:
                # Self-gates on batch.spec_info.future_indices; non-spec_v2
                # no-ops (ForwardBatch.init_new lazily computes the sum).
                gpu_only_lens = (
                    _is_hip
                    and self._confidence_budget_prepare is None
                    and not getattr(self.future_map, "needs_cpu_seq_lens", True)
                )
                if not gpu_only_lens:
                    self.future_map.resolve_seq_lens_cpu(batch)
                if self._confidence_budget_prepare is not None:
                    self._confidence_budget_prepare(batch, self.future_map)

                with self.forward_stream_ctx:
                    self.forward_stream.wait_stream(self.schedule_stream)
                    if gpu_only_lens:
                        # publish_ready was recorded on forward_stream: stream order
                        # fences the gather, no host sync / event wait needed.
                        self.future_map.resolve_seq_lens_cpu(batch, stream_ordered=True)
                    # resolve consumes SB staging (prefill_input_ids_cpu /
                    # mix_running_indices). Run OUTSIDE isolation so the
                    # snapshot captures the post-consume state — restoring
                    # post-forward must not un-consume staging.
                    input_ids_from_graph = self.resolve_forward_inputs(
                        batch, self.future_map
                    )

                    with self._forward_isolation(batch, overlap=True):
                        future_indices = batch.req_pool_indices

                        # Spec_v2 fires on_publish mid-worker (between verify and
                        # draft_extend) so schedule prep can overlap with draft_extend.
                        # Non-spec has no later work — scheduler publishes after return.
                        fwd_kwargs = {}
                        if not batch.spec_algorithm.is_none():
                            fwd_kwargs["on_publish"] = partial(
                                self.future_map.publish, future_indices
                            )
                            # Grammar-overlap-capable workers advance the grammar FSM
                            # inside verify() before building the bitmask; hand them the
                            # barrier that resolves the previous batch's committed
                            # tokens (overlapping the target forward).
                            if batch.spec_algorithm.supports_grammar_overlap():
                                fwd_kwargs["grammar_barrier"] = (
                                    self._advance_pending_grammar
                                )

                        if input_ids_from_graph:
                            fwd_kwargs["input_ids_from_graph"] = True

                        # FIXME: pp is not compatible with overlap
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, **fwd_kwargs
                        )
                        # Deferred decode graph I/O owns this step's relay.
                        if batch.spec_algorithm.is_none() and not input_ids_from_graph:
                            self.future_map.publish(future_indices, batch.seq_lens + 1)
                        # Park any refs the worker wants kept alive 2 iters
                        # (cross-stream tensor lifetime; pinned in the same
                        # ring slot as the SB attr snapshot).
                        if batch_result.extra_keep_alive_refs:
                            self.batch_record_buf[self.batch_record_ct].extend(
                                batch_result.extra_keep_alive_refs
                            )
                        if self.enable_unified_memory:
                            # Before copy_to_cpu, so the event covers only the forward.
                            batch_result.unified_forward_done = (
                                self._record_unified_forward(
                                    batch=batch,
                                    stream=self.forward_stream,
                                    written_tokens=batch.out_cache_loc,
                                )
                            )
                        # FIXME(lsyin): maybe move this to forward_batch_generation
                        batch_result.copy_done = self.device_module.Event()
                        if batch_result.delay_sample_func is None:
                            self._relay_forward_payload(
                                batch, future_indices, batch_result
                            )
                            if _is_hip:
                                # Cross-stream sync costs more than the tiny D2H it
                                # overlaps.
                                batch_result.copy_to_cpu(
                                    return_logprob=batch.return_logprob,
                                    return_hidden_states=batch.return_hidden_states,
                                )
                            else:
                                self._copy_result_to_cpu(batch_result, batch)
                        else:
                            batch_result.future_indices = future_indices

                # Next-iter input_ids relayed via future_map.
                batch.input_ids = None

                if not batch.spec_algorithm.is_none():
                    batch.spec_info = batch_result.next_draft_input
                    batch.spec_info.future_dsa_topk_indices_available = (
                        batch.spec_info.dsa_topk_indices is not None
                    )
                    batch.spec_info.future_indices = future_indices
            elif not batch.spec_algorithm.is_none():
                is_verify_round = get_parallel().pp_size > 1 and not (
                    batch.forward_mode.is_extend() or batch.is_extend_in_batch
                )
                # The relayed tree is what the requests carry between rounds;
                # the rebuild below swaps it for this round's verify input, so
                # hold on to it and put it back once the forward is done.
                relay_input = batch.spec_info if is_verify_round else None
                if is_verify_round:
                    # PP+spec decode: every stage rebuilds the same verify
                    # input from relayed per-req state (draft lives on the
                    # last stage only).
                    self._pp_spec_rebuild_verify_input(batch)
                if not self.pp_group.is_last_rank:
                    # PP+spec: non-last stages run only their model chunk on
                    # the verify-shaped batch; sampling, accept and draft all
                    # live on the last stage. The plain tp_worker path already
                    # returns pp_hidden_states_proxy_tensors for relay.
                    self.resolve_forward_inputs(batch, self.future_map)
                    if is_verify_round:
                        from sglang.srt.speculative.eagle_utils import (
                            eagle_prepare_for_verify,
                        )

                        # Isolation is load-bearing: eagle_prepare_for_verify
                        # mutates SB fields (forward_mode -> TARGET_VERIFY,
                        # input_ids, out_cache_loc); without the restore the
                        # next get_next_batch_to_run treats this decode batch
                        # as extend and re-merges it (duplicate reqs).
                        with self._forward_isolation(batch, overlap=False):
                            verify_forward_batch, can_run_cuda_graph = (
                                eagle_prepare_for_verify(
                                    batch.spec_info,
                                    self.req_to_token_pool,
                                    batch,
                                    self.tp_worker,
                                )
                            )
                            batch_result = self.tp_worker.forward_batch_generation(
                                batch=None,
                                forward_batch=verify_forward_batch,
                                pp_proxy_tensors=pp_proxy_tensors,
                                is_verify=True,
                            )
                        batch_result.can_run_cuda_graph = can_run_cuda_graph
                        # The isolation above restores batch.out_cache_loc, but
                        # this stage still has to compact its own accepted-path
                        # KV once the last stage relays which nodes it kept, so
                        # the verify slots have to outlive the forward.
                        batch_result.spec_verify_out_cache_loc = (
                            verify_forward_batch.out_cache_loc
                        )
                    else:
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, pp_proxy_tensors=pp_proxy_tensors
                        )
                    batch.input_ids = None
                    # The verify input is per-round; between iterations
                    # spec_info carries the relayed tree, which is
                    # merge/filter-safe.
                    batch.spec_info = relay_input
                else:
                    # Non-overlap: drive the V2 worker synchronously (no
                    # future_map relay / on_publish).
                    self.resolve_forward_inputs(batch, self.future_map)
                    with self._forward_isolation(batch, overlap=False):
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, pp_proxy_tensors=pp_proxy_tensors
                        )
                    # The isolation restore reverted the worker's in-forward SB edits;
                    # re-apply what must carry to the next iter. Under PP the
                    # tail draft already consumed the draft input in-round, and
                    # the next round's tree comes from the relay, so the last
                    # stage carries the same relayed tree as the others.
                    batch.spec_info = (
                        relay_input
                        if is_verify_round
                        else batch_result.next_draft_input
                    )
                    new_seq_lens = batch_result.new_seq_lens
                    pending_seq_lens_cpu = None
                    # Extend rounds return batch.seq_lens itself; copying it back
                    # would block the scheduler until the whole forward has run.
                    if new_seq_lens is not None and new_seq_lens is not batch.seq_lens:
                        batch.seq_lens = new_seq_lens
                        if batch.seq_lens_cpu is not None:
                            if new_seq_lens.numel() == 0:
                                batch.seq_lens_cpu = torch.empty(
                                    (0,), dtype=new_seq_lens.dtype
                                )
                                batch.seq_lens_sum = 0
                            else:
                                # Enqueue pinned async D2H before copy_to_cpu so
                                # new_seq_lens and result tensors transfer
                                # back-to-back behind the in-flight forward with
                                # a single host wait.
                                pending_seq_lens_cpu = async_d2h(new_seq_lens)
                    batch.input_ids = None  # rebuilt next iter from draft_token
                    self.update_cache_from_scheduler(batch, batch_result)
                    # Only the last PP rank owns real results requiring D2H; other ranks
                    # consume device tensors rebuilt from the output ring.
                    batch_result.copy_done = self.device_module.Event()
                    copied_to_cpu = (
                        batch_result.has_sampled_token_ids
                        and get_parallel().pp_size == 1
                    )
                    if copied_to_cpu:
                        batch_result.copy_to_cpu(
                            return_logprob=batch.return_logprob,
                            return_hidden_states=batch.return_hidden_states,
                        )
                    if pending_seq_lens_cpu is not None:
                        if not copied_to_cpu:
                            batch_result.copy_done.record()
                        batch_result.copy_done.synchronize()
                        batch_result.copy_done = None
                        batch.seq_lens_cpu = pending_seq_lens_cpu
                        batch.seq_lens_sum = sum(pending_seq_lens_cpu.tolist())
            else:
                kwargs = (
                    {"pp_proxy_tensors": pp_proxy_tensors}
                    if self.spec_algorithm.is_none()
                    else {}
                )
                if self.enable_lora and get_parallel().pp_size > 1:
                    kwargs["pp_loras"] = {
                        req.lora_id for req in self._get_all_pp_reqs()
                    }
                self.resolve_forward_inputs(batch, self.future_map)
                batch_result = self.model_worker.forward_batch_generation(
                    batch, **kwargs
                )
                if batch_result.has_sampled_token_ids:
                    # Non-spec: relay via future_map, gathered next iter.
                    self._relay_forward_payload(
                        batch, batch.req_pool_indices, batch_result
                    )
                    batch.input_ids = None
                self.update_cache_from_scheduler(batch, batch_result)
                self._copy_auxiliary_output_to_cpu(batch, batch_result)

            if self.uocr_runtime is not None:
                # Commit the overlap text before the next batch is built from this one.
                self.uocr_runtime.after_forward(batch, chunked_req=self.chunked_req)
            if (
                self.enable_unified_memory
                and not self.enable_overlap
                and get_parallel().pp_size > 1
            ):
                # A pipeline stage schedules its next microbatch while this
                # forward runs; the current stream is the one the forward ran on.
                # A single stage runs the forward on the schedule stream and
                # processes its result before the next allocation, so it records
                # nothing.
                batch_result.unified_forward_done = self._record_unified_forward(
                    batch=batch,
                    stream=self.device_module.current_stream(),
                    written_tokens=batch.out_cache_loc,
                )

            # These 2 values are needed for processing the output, but the values can be
            # modified by overlap schedule. So we have to copy them here so that
            # we can use the correct values in output processing.
            if batch.return_logprob or batch.return_hidden_states:
                batch_result.extend_input_len_per_req = (
                    list(batch.extend_lens) if batch.forward_mode.is_extend() else None
                )
            else:
                batch_result.extend_input_len_per_req = None

            if batch.return_logprob:
                batch_result.extend_logprob_start_len_per_req = (
                    batch.extend_logprob_start_lens
                )
            else:
                batch_result.extend_logprob_start_len_per_req = None

            ret = batch_result
        else:  # embedding or reward model
            if self.enable_overlap:
                self.record_batch_in_overlap(batch)
                with self.forward_stream_ctx:
                    self.forward_stream.wait_stream(self.schedule_stream)
                    self.resolve_forward_inputs(batch, self.future_map)
                    pooler_output, can_run_cuda_graph = (
                        self.tp_worker.forward_batch_embedding(batch)
                    )
                    ret = EmbeddingBatchResult(
                        embeddings=pooler_output.embeddings,
                        pooled_hidden_states=pooler_output.pooled_hidden_states,
                        can_run_cuda_graph=can_run_cuda_graph,
                    )
                    if self.enable_unified_memory:
                        # Before copy_to_cpu, so the event covers only the forward.
                        ret.unified_forward_done = self._record_unified_forward(
                            batch=batch,
                            stream=self.forward_stream,
                            written_tokens=batch.out_cache_loc,
                        )
                    ret.copy_to_cpu()
            else:
                self.resolve_forward_inputs(batch, self.future_map)
                pooler_output, can_run_cuda_graph = (
                    self.tp_worker.forward_batch_embedding(batch)
                )
                ret = EmbeddingBatchResult(
                    embeddings=pooler_output.embeddings,
                    pooled_hidden_states=pooler_output.pooled_hidden_states,
                    can_run_cuda_graph=can_run_cuda_graph,
                )

        if self.enable_unified_cache_external_linker:
            failed = self.tree_cache.finish_external_linker_loads(batch.reqs)
            if self.chunked_req in failed:
                # Result processing finishes the others; a chunked one is
                # released like a client abort so its next chunk never runs.
                self._pending_chunked_abort_req = self.chunked_req

        self._maybe_report_active_ranks()

        ret.forward_launch = launch
        return ret

    def _maybe_report_active_ranks(self) -> None:
        if not (self.attn_dp_enabled and get_exec().moe.elastic_ep_backend is not None):
            return
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
        from sglang.srt.elastic_ep.topology import (
            attn_replica_size,
            collapse_physical_rank_status,
        )

        inst = ElasticEPStateManager.instance()
        if inst is not None and inst.active_ranks_cpu is not None:
            dp_status = collapse_physical_rank_status(
                inst.active_ranks_cpu.tolist(),
                attn_replica_size(),
            )
            self.ipc_channels.send_to_tokenizer.send_output(
                ActiveRanksOutput(status=dp_status)
            )
        else:
            logger.debug("[Elastic EP] active rank state is unavailable")
            return

        model_runner = self.tp_worker.model_runner
        pending = model_runner._pending_elastic_scale_update
        if pending is not None:
            self.ipc_channels.send_to_tokenizer.send_output(pending)
            model_runner._pending_elastic_scale_update = None

    def _relay_forward_payload(
        self,
        batch: ScheduleBatch,
        future_indices: torch.Tensor,
        batch_result: GenerationBatchResult,
    ) -> None:
        """Stash this iter's relay payload for next iter's resolve_forward_inputs."""
        if self.spec_algorithm.is_ngram():
            if batch_result.next_draft_input is not None:
                payload = RelayPayload.from_ngram(batch_result.next_draft_input)
                self.future_map.stash(future_indices, payload)
            return
        if batch_result.next_draft_input is not None:
            payload = RelayPayload.from_draft_input(batch_result.next_draft_input)
        elif batch_result.has_sampled_token_ids:
            payload = RelayPayload(bonus_tokens=batch_result.next_token_ids)
        else:
            return
        if batch.beam_tail is not None:
            # The worker sliced the tail off before sampling, so sampled tokens
            # cover only the reqs-aligned rows; the coordinator relays the rest.
            future_indices = future_indices[: batch.beam_tail.num_base_rows]
        if self.uocr_runtime is not None:
            # The decode graph reads its relay; a step it did not publish seeds it.
            self.uocr_runtime.relay_result(batch, batch_result, future_indices)
        self.future_map.relay(
            future_indices,
            payload,
            draft_input=batch_result.next_draft_input,
            accepted_lengths=batch_result.accept_lens,
            allow_defer=batch.beam_tail is None,
        )
        self.beam_coordinator.maybe_select_and_relay(
            batch, batch_result, chunked_req=self.chunked_req
        )

    def _copy_auxiliary_output_to_cpu(
        self,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ) -> None:
        logits_output = result.logits_output
        if (
            logits_output is None
            or (
                logits_output.auxiliary_device_output is None
                and result.forward_auxiliary_output is None
            )
            or result.auxiliary_host_output is not None
        ):
            return
        # PP transports the device output to the first rank before copying it.
        if get_parallel().pp_size > 1:
            return
        if result.copy_done is not None:
            raise RuntimeError(
                "generation result has an uncopied auxiliary output after its "
                "device-to-host copy was scheduled"
            )
        result.copy_done = self.device_module.Event()
        result.copy_to_cpu(
            return_logprob=batch.return_logprob,
            return_hidden_states=batch.return_hidden_states,
        )

    def _copy_result_to_cpu(
        self, batch_result: GenerationBatchResult, batch: ScheduleBatch
    ) -> None:
        """Issue the result readback on copy_stream so it overlaps the next forward.

        copy_stream is a leaf gated by copy_done that forward_stream never waits
        for. Under Confidential Computing the copy would block this thread until
        the forward is done, so the worker issues it from its own thread instead.
        """
        copy_fn = partial(
            batch_result.copy_to_cpu,
            return_logprob=batch.return_logprob,
            return_hidden_states=batch.return_hidden_states,
        )
        self.copy_stream.wait_stream(self.forward_stream)
        if batch_result.side_stream_done is not None:
            self.copy_stream.wait_event(batch_result.side_stream_done)
        with self.copy_stream_ctx:
            if not self.enable_async_d2h_copy:
                copy_fn()
            elif batch.return_hidden_states or batch.spec_algorithm.is_dspark():
                # Hidden states and the DSpark accept lengths are views of CUDA
                # graph buffers that the next replay rewrites; only a copy queued
                # right behind this forward reads them in time.
                copy_fn()
            else:
                batch_result.copy_done = self.async_d2h_worker.submit(copy_fn)

    def launch_batch_sample_if_needed(
        self, batch_result: GenerationBatchResult, cur_batch: ScheduleBatch
    ) -> Union[GenerationBatchResult]:
        # TODO(lsyin): make the delayed sample a default behavior after
        # unifying the forward_batch_generation interface (related to spec V2).
        if batch_result is None or batch_result.delay_sample_func is None:
            return

        with self.forward_stream_ctx:
            self.forward_stream.wait_stream(self.schedule_stream)
            _batch_result = batch_result.delay_sample_func()
            assert _batch_result is batch_result
            # Delay-sample is non-spec only; relays the sampled bonus tokens.
            self._relay_forward_payload(
                cur_batch, batch_result.future_indices, batch_result
            )

        self._copy_result_to_cpu(batch_result, cur_batch)

        # Release the closure and large GPU tensors that are no longer needed.
        # The delay_sample_func closure captures forward_batch (which holds
        # sampling_info with vocab_mask) and logits_output (which holds
        # next_token_logits). Without clearing these, they stay alive via
        # batch_result in result_queue and batch_record_buf until the next
        # iteration, causing a steady VRAM leak with structured output.
        batch_result.delay_sample_func = None
        if batch_result.logits_output is not None:
            batch_result.logits_output.next_token_logits = None

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_BATCH_RESULT)
    def process_batch_result(
        self,
        batch: ScheduleBatch,
        result: Union[GenerationBatchResult, EmbeddingBatchResult],
    ):
        self.deferred_responses.stream_released()
        # Flush async trace ops here: in overlap mode this CPU work runs while
        # the next batch's GPU forward is in flight, giving free overlap.
        flush_trace_batch(batch.reqs)
        # Extend and idle results always publish; decode steps are throttled
        # to the publish interval. An idle batch exists only to join
        # attention-DP collectives while other ranks have work, and on_idle
        # never runs then, so a throttled idle rank's snapshot would lag its
        # queues by many group steps.
        force_publish = batch.forward_mode.is_extend() or batch.forward_mode.is_idle()
        snapshot = self.publish_load_snapshot(force=force_publish)
        # Router-facing gauge on the dedicated PUB socket, reusing the
        # snapshot above rather than walking the queues again.
        self.load_publisher.publish_load_stat(
            self.load_inquirer.get_loads,
            force=force_publish,
            snapshot=snapshot,
        )

        if batch.forward_mode.is_decode():
            self.batch_result_processor.process_batch_result_decode(batch, result)
        elif batch.forward_mode.is_extend():
            if batch.is_dllm():
                self.process_batch_result_dllm(batch, result)
            elif self.disaggregation_mode == DisaggregationMode.PREFILL:
                self.process_batch_result_disagg_prefill(batch, result)
            else:
                self.batch_result_processor.process_batch_result_prefill(batch, result)
        elif batch.forward_mode.is_prebuilt():
            # An inner idle batch ran a forward (`_run_batch_prebuilt`), and
            # its launch is this result's: the host sees that forward end
            # before the step is processed.
            copy_done = getattr(result, "copy_done", None)
            if copy_done is not None:
                copy_done.synchronize()
            self.batch_result_processor.process_batch_result_prebuilt(batch)
        elif batch.forward_mode.is_idle():
            self.batch_result_processor.process_batch_result_idle(batch, result)
        self._on_step_processed(batch, result)

        # Submit this batch's queued host backups before the next scheduler step.
        self.tree_cache.flush_pending_backups()

        self._record_step_counters(batch, result)

        self.metrics_reporter.log_batch_result_stats(batch, result)

        # Emit forward pass metrics (every iteration when enabled)
        if self.enable_fpm:
            self.metrics_reporter._emit_forward_pass_metrics(batch, result)

        self._maybe_clear_mm_inputs(batch)
        self.maybe_send_health_check_signal()
        self.metrics_reporter.update_device_timer()

    def _record_step_counters(
        self, batch: ScheduleBatch, result: GenerationBatchResult
    ) -> None:
        mode = batch.forward_mode
        is_prefill = mode.is_extend_without_speculative()
        if not (is_prefill or mode.is_decode() or mode.is_target_verify()):
            return
        if all(is_health_check_generate_req(req) for req in batch.reqs):
            return
        start_iter, start_ts = batch.forward_iter, batch.launch_ts
        prev = self._prev_step
        self._prev_step = (batch.forward_iter, batch.launch_ts, is_prefill)
        # An idle pass keeps forward_iter contiguous (forward_ct advances in run_batch).
        contiguous = False
        if prev is not None:
            prev_iter, prev_launch_ts, prev_is_prefill = prev
            contiguous = (
                not batch.after_idle_gap
                and prev_iter + 1 == start_iter
                and prev_is_prefill == is_prefill
            )
        if is_prefill:
            # Completion boundaries include the burst tail and scheduling overhead
            # without double-counting overlapping launch-to-result spans.
            end_ts = time.monotonic()
            prev_end_ts = self._prev_prefill_end_ts
            self._prev_prefill_end_ts = end_ts
            if prev_end_ts is not None:
                # A new burst or mode can still overlap an earlier prefill.
                start_ts = prev_end_ts if contiguous else max(start_ts, prev_end_ts)
            paused = self.pause_state.consume_paused_time(start_ts, end_ts)
            step_us = int((end_ts - start_ts - paused) * 1e6)
        else:
            # Decode regression uses launch cadence and skips boundaries.
            if not contiguous:
                return
            step_us = int((batch.launch_ts - prev_launch_ts) * 1e6)
        # Only decode cadence is capped; a long prefill chunk is real busy time.
        if step_us <= 0 or (not is_prefill and step_us >= STEP_MAX_US):
            return
        if is_prefill:
            self.total_prefill_busy_us += step_us
            self.total_prefill_uncached_tokens += batch.extend_num_tokens
        else:
            batch_size = len(batch.reqs)
            _accumulate_decode_moment(
                self.decode_moment_totals,
                batch_size,
                step_us,
                result.get_num_generated_tokens(batch_size),
            )

    # 【干什么】健康检查的请求排在长 prompt 后面时，直接回复，不让它干等。
    def _ack_waiting_health_checks(self) -> None:
        # 找出等待队列里的健康检查。
        probes = [r for r in self.waiting_queue if is_health_check_generate_req(r)]
        # 没有；或者队列里只有健康检查，而且没有处理到一半的长 prompt。
        # A lone probe runs: its forward pass is the check. Behind a prompt or a
        # chunked prefill it would wait out every chunk, so it is acknowledged.
        if not probes or (
            len(probes) == len(self.waiting_queue) and self.chunked_req is None
        ):
            # 让它正常执行，真的跑一次前向才最能说明问题。
            return
        # [略过] 是不是 PD 分离的 prefill 端。
        is_prefill = self.disaggregation_mode == DisaggregationMode.PREFILL
        # 逐条处理。
        for probe in probes:
            # 记下要回复谁。
            self.return_health_check_ipcs.append(probe.http_worker_ipc)
            # [略过] 调试用的记录。
            # The acknowledgement is the probe's final output.
            record_send(probe, "health_check")
            # [略过] prefill 端。
            # Released as _abort_waiting does, without an abort to the tokenizer.
            if is_prefill:
                # [略过] 释放传输用的资源。
                self.release_prefill_sender(probe, abort_sender=True)
            # 标记为结束。
            probe.finish_outside_step(FINISH_ABORT())
            # 释放资源，从队列里移除。
            self.request_retirer.release(probe, checkpoint=False)

    # 【干什么】回复之前记下的健康检查，每次调用最多回复一条。
    def maybe_send_health_check_signal(self):
        # 有要回复的。
        if self.return_health_check_ipcs:
            # [略过] 内嵌的 Rust 服务。
            # Return some signal for the health check.
            # This is used to prevent the health check signal being blocked by long context prefill.
            # However, one minor issue is that this code path does not check the status of detokenizer manager.
            if self.rust_server is not None:
                # [略过] 一次回复就够，全部清空。
                # The zmq tokenizer socket is not consumed in Rust mode. Rust
                # probes share one heartbeat, so one acknowledgement answers
                # every probe skipped so far.
                self.return_health_check_ipcs.clear()
                # [略过] 发送回复。
                self.rust_server.push_health_ack()
            # 默认走这里。
            else:
                # 取出最早的一条，发回给它。
                self.ipc_channels.send_to_tokenizer.send_output(
                    HealthCheckOutput(
                        http_worker_ipc=self.return_health_check_ipcs.popleft()
                    )
                )

    def add_external_corpus(
        self, recv_req: AddExternalCorpusReqInput
    ) -> Optional[AddExternalCorpusReqOutput]:
        if self.external_corpus_manager is None:
            return AddExternalCorpusReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        return self.external_corpus_manager.add(recv_req)

    def remove_external_corpus(
        self, recv_req: RemoveExternalCorpusReqInput
    ) -> RemoveExternalCorpusReqOutput:
        if self.external_corpus_manager is None:
            return RemoveExternalCorpusReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        return self.external_corpus_manager.remove(recv_req)

    def list_external_corpora(
        self, recv_req: ListExternalCorporaReqInput
    ) -> ListExternalCorporaReqOutput:
        if self.external_corpus_manager is None:
            return ListExternalCorporaReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        return self.external_corpus_manager.list(recv_req)

    def clear_hicache_storage_wrapped(self, recv_req: ClearHiCacheReqInput):
        if self.enable_hierarchical_cache or self.enable_lmcache:
            self.tree_cache.clear_storage_backend()
            logger.info("Hierarchical cache or LMCache cleared successfully!")
            if_success = True
        else:
            logging.warning("Hierarchical cache or LMCache is not enabled.")
            if_success = False
        return ClearHiCacheReqOutput(success=if_success)

    @scheduler_stage_method(SCHEDULER_STAGE_IDLE)
    def on_idle(self):
        """Idle housekeeping: guard, check, metrics, reset, sleep."""
        self.dp_attn_adapter.drop_sync_wait_carry()
        self.deferred_responses.stream_released()
        # Flush any health-check signal deferred while the engine was busy.
        self.maybe_send_health_check_signal()

        # Publish before the fully-idle gate: a no-batch-but-not-idle stall
        # (queues parked under KV pressure / disagg transfer) has no
        # process_batch_result to publish the growing gauge, and gating here
        # froze /get_loads, DP balancing, and the LoadStat for the stall. This
        # path is polled repeatedly, so a wall-clock floor bounds the
        # O(queue) get_loads for both sinks; the fully-idle publish runs
        # post-flush below.
        fully_idle = self.is_fully_idle()
        if not fully_idle:
            self.metrics_reporter.record_scheduler_active(time.monotonic_ns())
            now = time.monotonic()
            if now - self._last_stall_publish_ts >= LOAD_STALL_REFRESH_S:
                self._last_stall_publish_ts = now
                snapshot = self.publish_load_snapshot(force=True)
                self.load_publisher.publish_load_stat(
                    self.load_inquirer.get_loads, force=True, snapshot=snapshot
                )
            if (
                self.enable_hicache_storage
                or self.disaggregation_mode != DisaggregationMode.NULL
                or self.enable_lmcache
                or self.deferred_responses.has_pending()
                or (
                    self.enable_unified_cache_external_linker
                    and self.tree_cache.linker.prefetches
                )
            ):
                # Storage, transfer, and deferred-output workers need the GIL
                # between I/O calls. Singleton PD polls no longer yield through
                # a collective.
                time.sleep(0)
            self.request_receiver.wait_for_progress()
            return
        self.metrics_reporter.record_scheduler_idle()

        if self.enable_unified_memory:
            self.token_to_kv_pool_allocator.flush_opportunistic()

        self.invariant_checker.run(CheckPhase.IDLE)
        self.gc_freezer.on_idle(self.forward_ct)

        # metrics every 30s
        self.metrics_reporter._maybe_log_idle_metrics()

        # kv event publishing
        self.kv_events_publisher.publish_kv_events()

        # reset token ratio
        self.new_token_ratio_tracker.reset()

        # Fully-idle publish, post-flush so the gauge reflects compacted KV.
        # Forced (immediate) so the busy->idle transition is never delayed.
        snapshot = self.publish_load_snapshot(force=True)
        self.load_publisher.publish_load_stat(
            self.load_inquirer.get_loads, force=True, snapshot=snapshot
        )

        if self.deferred_responses.has_pending():
            # Held responses are released by polling, not by a socket event:
            # keep polling, and yield the GIL to the completion's worker.
            time.sleep(0)
        else:
            # sleep until next event
            self.maybe_sleep_on_idle()
        self.metrics_reporter.record_scheduler_idle()

    def _record_scheduler_state_for_paused_engine(self) -> None:
        if self.deferred_responses.has_pending():
            self.deferred_responses.stream_released()
            time.sleep(0)
        if self.is_fully_idle():
            self.metrics_reporter.record_scheduler_idle()
        else:
            self.metrics_reporter.record_scheduler_active(time.monotonic_ns())
        # Paused loops skip on_idle; publish here so a pause-time flush_cache
        # (weight update) reaches KV-event routers before resume.
        self.kv_events_publisher.publish_kv_events()

    def is_fully_idle(self, for_health_check=False, ignore_waiting=False) -> bool:
        # Health check piggybacks on running requests in process_output.
        # Only running_batch + waiting_queue guarantee active GPU processing;
        # disagg queues (bootstrap/prealloc/transfer) may have items without
        # any request actually running on GPU — e.g. stuck handshake, full
        # KV cache, or stalled transfer — so they can't carry health info.
        # Batch running status
        idle = (
            self.running_batch.is_empty()
            and (self.last_batch is None or self.last_batch.is_empty())
            and (not self.enable_overlap or len(self.result_queue) == 0)
            and self._pp_microbatches_drained()
        )

        lists = self.request_lists()
        if for_health_check:
            busy_lists = {ListKind.CHUNKED, ListKind.WAITING}
            if not self.pause_state.paused:
                busy_lists.add(ListKind.PD_RETRACTED)
        else:
            busy_lists = lists.keys() - {
                # Their steps are counted through the batches above.
                ListKind.DECODING,
                ListKind.PREFILL_LAUNCHED,
                # Only the part the last round ran is counted, via last_batch.
                ListKind.DLLM,
                # Held across a weight update, whose cache flush needs idle.
                ListKind.PD_HELD,
                # Counted by uocr blocks_flush below.
                ListKind.UOCR_PARKED,
                ListKind.UOCR_RELEASED,
                # Finished, and held only on the output rank; all ranks must agree.
                ListKind.DEFERRED,
            }
        if ignore_waiting:
            busy_lists.discard(ListKind.WAITING)
            # A PD-decode request waiting with its transferred KV still owns
            # its request row; a flush would free it.
            idle &= not any(r.kv.holds_kv for r in self.waiting_queue)
        idle &= not any(lists.get(name) for name in busy_lists)

        if not for_health_check:
            idle &= not self.request_receiver.has_pending()
            if self.uocr_runtime is not None:
                idle &= not self.uocr_runtime.blocks_flush(
                    ignore_waiting=ignore_waiting
                )
            if (
                self.disaggregation_mode == DisaggregationMode.DECODE
                and self.decode_offload_manager is not None
            ):
                idle &= len(self.decode_offload_manager.ongoing_offload) == 0

            # HiCache: in-flight async ops (GPU↔Host↔L3) must drain before
            # destructive operations like attach/detach/flush_cache.
            if self.enable_hierarchical_cache:
                tc = self.tree_cache
                idle &= len(tc.ongoing_write_through) == 0
                idle &= len(tc.ongoing_load_back) == 0
                if tc.enable_storage:
                    idle &= len(tc.ongoing_prefetch) == 0
                    idle &= len(tc.ongoing_backup) == 0
                    if get_memory().hicache_host_memory_mode == "buffer_only":
                        # Queued writes, staged prefetches, and in-flight
                        # storage writes still hold host staging
                        # (buffer-mode unified tree only).
                        idle &= tc.buffer_pipeline.is_idle()
            elif self.enable_lmcache:
                idle &= not self.tree_cache.has_pending_cache_operations()

            if self.enable_unified_cache_external_linker:
                idle &= not self.tree_cache.linker.prefetches

        return idle

    def _pp_microbatches_drained(self) -> bool:
        if get_parallel().pp_size == 1:
            return True
        return all(x.is_empty() for x in self.running_mbs) and all(
            mb is None or mb.is_empty() for mb in self.mbs
        )

    def attach_hicache_storage_wrapped(
        self, recv_req: AttachHiCacheStorageReqInput
    ) -> AttachHiCacheStorageReqOutput:
        if not self.enable_hierarchical_cache:
            return AttachHiCacheStorageReqOutput(
                success=False, message="Hierarchical cache is not enabled."
            )

        if not self.is_fully_idle():
            return AttachHiCacheStorageReqOutput(
                success=False,
                message=(
                    "Reject attach: scheduler is not idle. "
                    f"#queue-req={len(self.waiting_queue)} "
                    f"#running-req={len(self.running_batch.reqs)}"
                ),
            )

        if not hasattr(self.tree_cache, "attach_storage_backend"):
            return AttachHiCacheStorageReqOutput(
                success=False,
                message="Current tree_cache implementation does not support dynamic attach.",
            )

        try:
            ok, msg = self.tree_cache.attach_storage_backend(
                storage_backend=recv_req.hicache_storage_backend,
                storage_backend_extra_config_json=recv_req.hicache_storage_backend_extra_config_json,
                served_model_name=get_serving().served_model_name,
                hicache_storage_prefetch_policy=recv_req.hicache_storage_prefetch_policy,
                hicache_write_policy=recv_req.hicache_write_policy,
            )
        except Exception as e:
            logger.exception("Attach HiCache storage backend failed with exception.")
            return AttachHiCacheStorageReqOutput(success=False, message=str(e))
        if ok:
            self.enable_hicache_storage = True
            hicache_fields = {
                "hicache_storage_backend": recv_req.hicache_storage_backend
            }
            if recv_req.hicache_storage_backend_extra_config_json is not None:
                hicache_fields["hicache_storage_backend_extra_config"] = (
                    recv_req.hicache_storage_backend_extra_config_json
                )
            if recv_req.hicache_storage_prefetch_policy is not None:
                hicache_fields["hicache_storage_prefetch_policy"] = (
                    recv_req.hicache_storage_prefetch_policy
                )
            if recv_req.hicache_write_policy is not None:
                hicache_fields["hicache_write_policy"] = recv_req.hicache_write_policy
            get_context().override("scheduler.attach_hicache", **hicache_fields)
            logger.info(
                f"Attached HiCache storage backend: {recv_req.hicache_storage_backend}"
            )
        return AttachHiCacheStorageReqOutput(success=ok, message=msg)

    def detach_hicache_storage_wrapped(
        self, recv_req: DetachHiCacheStorageReqInput
    ) -> DetachHiCacheStorageReqOutput:
        if not self.enable_hierarchical_cache:
            return DetachHiCacheStorageReqOutput(
                success=False, message="Hierarchical cache is not enabled."
            )

        if not self.is_fully_idle():
            return DetachHiCacheStorageReqOutput(
                success=False,
                message=(
                    "Reject detach: scheduler is not idle. "
                    f"#queue-req={len(self.waiting_queue)} "
                    f"#running-req={len(self.running_batch.reqs)}"
                ),
            )

        if not hasattr(self.tree_cache, "detach_storage_backend"):
            return DetachHiCacheStorageReqOutput(
                success=False,
                message="Current tree_cache implementation does not support dynamic detach.",
            )

        # Idempotent detach: even if scheduler thinks storage is disabled, we still
        # attempt best-effort cleanup in tree_cache (it may have leftover state).
        try:
            ok, msg = self.tree_cache.detach_storage_backend()
        except Exception as e:
            logger.exception("Detach HiCache storage backend failed with exception.")
            return DetachHiCacheStorageReqOutput(success=False, message=str(e))

        if ok or (not self.enable_hicache_storage):
            # Treat "already disabled / nothing to do" as success for idempotence.
            self.enable_hicache_storage = False
            get_context().override(
                "scheduler.detach_hicache",
                hicache_storage_backend=None,
                hicache_storage_backend_extra_config=None,
            )
            logger.info("Detached HiCache storage backend.")
            return DetachHiCacheStorageReqOutput(
                success=True, message=msg or "HiCache storage backend is detached."
            )

        return DetachHiCacheStorageReqOutput(success=False, message=msg)

    def flush_cache(self, empty_cache: bool = True):
        """Flush memory pools (e.g., KV cache, Mamba cache) and optionally empty device allocator cache."""
        if self.is_fully_idle(ignore_waiting=self.pause_state.paused):
            self.cur_batch_for_debug = None
            self.last_batch = None
            if self.uocr_runtime is not None:
                # Before the pool clear, which returns the retained windows' KV.
                self._abort_uocr_doc_windows(
                    self.uocr_runtime.reset(),
                    finished_reason={
                        "type": "abort",
                        "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                        "message": "The cache was flushed while this document "
                        "window waited for the previous one.",
                    },
                )
            self.tree_cache.reset()
            self.req_to_token_pool.clear()
            self.token_to_kv_pool_allocator.clear()
            self.req_to_token_pool.reset_aux_cache_allocator()
            self.grammar_manager.clear()
            self.metrics_reporter.reset_metrics()

            if self.draft_worker:
                self.draft_worker.clear_cache_pool()

            if empty_cache:
                current_platform.empty_cache()
            # Per-DP-group leader logs once: ranks within a DP group are
            # state-synchronous, but DP groups may diverge.
            if self.metrics_reporter.is_stats_logging_rank:
                logger.info("Cache flushed successfully!")
            self.invariant_checker.run(CheckPhase.FLUSH)
            self.gc_freezer.on_cache_reset()
            success = True
        else:
            logging.warning(
                f"Cache not flushed because there are pending requests. "
                f"#queue-req: {len(self.waiting_queue)}, "
                f"#running-req: {len(self.running_batch.reqs)}"
            )
            success = False
        return success

    # 【干什么】查询内部状态。
    def get_internal_state(self, recv_req: GetInternalStateReq):
        # 交给组件处理。
        return self.internal_state.get_internal_state(recv_req)

    def _hicache_l3_layout(self) -> dict:
        from sglang.srt.mem_cache.hicache_storage import disabled_l3_layout

        if self.enable_unified_cache_external_linker:
            return self._linker_l3_layout()
        if not self.enable_hierarchical_cache:
            return disabled_l3_layout(
                "Hierarchical cache is disabled", page_size=self.page_size
            )

        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeStore,
        )
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        tree_cache = self.tree_cache
        controller = tree_cache.cache_controller
        if controller is None:
            return disabled_l3_layout(
                "HiCache controller is not attached", page_size=self.page_size
            )
        storage_backend = controller.storage_backend
        if not isinstance(storage_backend, MooncakeStore):
            return disabled_l3_layout(
                "Mooncake storage is not attached",
                backend=controller.storage_backend_type,
                page_size=self.page_size,
            )

        sidecar_pool_specs = ()
        window_trailing_pages = {}
        if isinstance(tree_cache, UnifiedRadixCache):
            sidecar_pool_specs = tree_cache.sidecar_pool_specs
            window_trailing_pages = {
                str(window.pool_name): window.full_window_pages
                for window in (
                    tree_cache.components[ct] for ct in tree_cache.window_slots()
                )
            }
        return storage_backend.describe_l3_object_layout(
            sidecar_pool_specs=sidecar_pool_specs,
            window_trailing_pages=window_trailing_pages,
            page_size=self.page_size,
        )

    def _linker_l3_layout(self) -> dict:
        """The direct external linker's Mooncake objects, described like HiCache's:
        the linker writes through its own MooncakeStore with the same key builders."""
        from sglang.srt.mem_cache.hicache_storage import (
            PoolHitPolicy,
            PoolName,
            SidecarPoolSpec,
            disabled_l3_layout,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
            MooncakeDirectLinker,
        )

        tree_cache = self.tree_cache
        wrapper = tree_cache.linker
        cache_linker = wrapper.cache_linker if wrapper is not None else None
        if not isinstance(cache_linker, MooncakeDirectLinker):
            return disabled_l3_layout(
                (
                    "External linker storage is not Mooncake"
                    if wrapper is not None
                    else "Mooncake external linker is not attached"
                ),
                backend=get_memory().unified_cache_external_linker_backend,
                page_size=self.page_size,
            )
        # Linker keys embed the attention-CP rank, so each CP shard is its own object.
        if get_parallel().attn_cp_size > 1:
            return disabled_l3_layout(
                "External L3 layout does not support attention context parallelism",
                backend="mooncake",
                page_size=self.page_size,
            )
        storage = cache_linker.storage
        window_trailing_pages = {
            str(window.pool_name): window.full_window_pages
            for window in (
                tree_cache.components[ct] for ct in tree_cache.window_slots()
            )
        }
        # The linker never fills tree_cache.sidecar_pool_specs; resolve_transfers
        # gives each entry its index source's hit policy, so mirror that here.
        trailing_sources = {str(PoolName.MAMBA), *window_trailing_pages}
        sidecar_pool_specs = [
            SidecarPoolSpec(
                pool_name=entry.name,
                indices_from_pool=entry.indices_from_pool,
                hit_policy=(
                    PoolHitPolicy.TRAILING_PAGES
                    if str(entry.indices_from_pool) in trailing_sources
                    else PoolHitPolicy.ALL_PAGES
                ),
            )
            for entry in storage.mem_pool_host.entries
            if entry.indices_from_pool != entry.name
        ]
        return storage.describe_l3_object_layout(
            sidecar_pool_specs=sidecar_pool_specs,
            window_trailing_pages=window_trailing_pages,
            page_size=self.page_size,
        )

    def get_hicache_l3_cache_layout(self, recv_req: GetHiCacheL3LayoutReq):
        """Reply with the same external L3 layout used by the startup handshake."""
        from sglang.srt.utils.msgspec_utils import msgspec_to_builtins

        return GetHiCacheL3LayoutReqOutput(
            layout=msgspec_to_builtins(self._hicache_l3_layout())
        )

    # 【干什么】修改内部状态，例如运行中调整部分参数。
    def set_internal_state(self, recv_req: SetInternalStateReq):
        # 交给组件处理。
        return self.internal_state.set_internal_state(recv_req)

    # 【干什么】把权重保存到远程。由 collective_rpc 调用。
    def save_remote_model(self, **kwargs):
        # 交给更新权重的组件。
        self.weight_updater.save_remote_model(kwargs)

    # 【干什么】每张卡各自保存自己那部分权重。由 collective_rpc 调用。
    def save_sharded_model(self, **kwargs):
        # 交给更新权重的组件。
        self.weight_updater.save_sharded_model(kwargs)

    # 【干什么】执行 Engine.collective_rpc 指定的方法。
    def handle_rpc_request(self, recv_req: RpcReqInput):
        # Handle RPC requests
        logger.info(
            f"handle_rpc_request: {recv_req.method}, param: {recv_req.parameters}"
        )

        # 先当作成功。
        success = True
        # 存放异常。
        exec = None
        try:
            # 按名字找到本对象的方法。
            func = getattr(self, recv_req.method)
            # 有参数。
            if recv_req.parameters is not None:
                # 带参数调用。
                func(**recv_req.parameters)
            # 没有参数。
            else:
                # 直接调用。
                func()
        # 出错了。
        except Exception as e:
            # 标记为失败。
            success = False
            # 保存异常。
            exec = e
            logger.error(f"Failed to call rpc {recv_req.method}: {str(e)}")

        # 等 TP 组里所有的卡都执行完，保证返回时大家都已完成。
        barrier(group=self.tp_group.cpu_group)
        # 返回是否成功和错误信息。
        return RpcReqOutput(success=success, message="" if not exec else str(exec))

    def handle_update_weight_version(
        self, recv_req: UpdateWeightVersionReqInput
    ) -> UpdateWeightVersionReqOutput:
        self.record_weight_version_change(new_version=recv_req.new_version)
        return UpdateWeightVersionReqOutput()

    def record_weight_version_change(self, new_version: Optional[str]) -> None:
        if new_version is None or new_version == get_serving().weight_version:
            return

        old_version = get_serving().weight_version
        get_context().override("scheduler.weight_version", weight_version=new_version)

        live_reqs = [req for reqs in self.request_lists().values() for req in reqs]
        num_recorded = record_weight_version_events(live_reqs, old_version=old_version)
        logger.info(
            f"Weight version changed. {old_version=} {new_version=} {num_recorded=}"
        )

    def collect_inflight_reqs(self) -> Set[Req]:
        inflight_reqs = {
            req
            for batch in self._collect_inflight_batches()
            if batch is not None
            for req in batch.reqs
        }
        # Prefilled and in no batch until their host copy lands.
        inflight_reqs.update(self.request_lists().get(ListKind.HISPARSE_STAGING, ()))
        return inflight_reqs

    def _collect_inflight_batches(self) -> list[ScheduleBatch | None]:
        if get_parallel().pp_size == 1:
            inflight_batches = [self.running_batch, self.last_batch]
        else:
            inflight_batches = [*self.running_mbs, *self.mbs]
        if self.enable_continuous_input_polling and self.result_queue:
            # Polling can run intake before the newest queued batch becomes last_batch.
            inflight_batches.extend(batch for batch, _ in self.result_queue)
        return inflight_batches

    def _abort_waiting(self, recv_req: AbortReq) -> None:
        is_decode = self.disaggregation_mode == DisaggregationMode.DECODE
        is_prefill = self.disaggregation_mode == DisaggregationMode.PREFILL
        for req in [r for r in self.waiting_queue if recv_req.matches(r.rid)]:
            if is_prefill:
                # A PD prefill request may hold KV its sender still reads; abort
                # the sender before that KV is freed.
                self.release_prefill_sender(req, abort_sender=True)
            # Without the initiator's reason the tokenizer falls back to a
            # generic abort message.
            self.request_retirer.abort(
                req, finished_reason=recv_req.finished_reason, checkpoint=is_decode
            )
            logger.debug(f"Abort queued request. {req.rid=}")

    def _abort_chunked(self, recv_req: AbortReq) -> None:
        """Mark the chunked request; `process_pending_chunked_abort` aborts it at
        the next schedule."""
        if (chunked_req := self.chunked_req) is not None:
            if recv_req.matches(chunked_req.rid):
                self._pending_chunked_abort_req = chunked_req

    def abort_request(self, recv_req: AbortReq):
        # Abort requests still waiting for encoder embeddings (EPD language-only)
        if self.mm_receiver is not None:
            self.mm_receiver.abort_waiting_requests(recv_req)

        for request_list in self.request_lists().values():
            request_list.abort(recv_req)

        # Delete requests in the running batch
        for req in self.collect_inflight_reqs():
            if not req.finished() and recv_req.matches(req.rid):
                # A running request is finished through `request_finish` and
                # still runs one decode forward pass.
                # Then we reuse all existing code to clean up the KV cache allocation.
                logger.debug(f"Abort running request. {req.rid=}")
                if recv_req.abort_message:
                    # Timeout aborts carry an SLA message + 503 for the client.
                    req.request_finish(
                        FINISH_ABORT(
                            recv_req.abort_message, HTTPStatus.SERVICE_UNAVAILABLE
                        )
                    )
                else:
                    req.request_finish(FINISH_ABORT())

    def pause_generation(self, recv_req: PauseGenerationReqInput):
        assert recv_req.mode in ("in_place", "retract")
        self.pause_state.pause()

        if recv_req.mode == "in_place":
            # In-place pause: just set the flag and return immediately.
            # All scheduler state (running_batch, last_batch, chunked_req,
            # result_queue) is left untouched. On resume, the normal event
            # loop (get_next_batch_to_run) handles last_batch merge,
            # chunked_req cleanup, and overlap result processing through
            # the standard code paths. This avoids duplicating batch
            # manipulation logic and the accounting bugs that come with it.
            self.pause_state.start_window()
            return

        if get_parallel().pp_size > 1:
            # The PP loops hold this pause until no micro-batch is in flight.
            self.pause_state.start_window()
            self._pp_retract_microbatches()
            self._publish_paused_state()
            return

        if self.enable_overlap and self.last_batch:
            if (
                self.disaggregation_mode == DisaggregationMode.PREFILL
                and (req := self.chunked_req) is not None
            ):
                # Retract skips the chunk step that sets this result's KV send boundary.
                req.tmp_end_idx = min(req.extend_end, len(req.origin_input_ids))
            tmp_batch, tmp_result = self.result_queue.popleft()
            self.process_batch_result(tmp_batch, tmp_result)
        elif self.enable_overlap_mlx:
            self._drain_mlx_pending_jobs()
        # The pause starts once the in-flight result has drained.
        self.pause_state.start_window()
        self._retract_batches([(self.running_batch, self.last_batch)])
        self.last_batch = None
        self.cur_batch_for_debug = None
        self._publish_paused_state()

    def _retract_batches(
        self, batches: List[Tuple[ScheduleBatch, Optional[ScheduleBatch]]]
    ) -> None:
        """Retract every request that holds KV, once for the whole pause; `batches`
        holds one `(running_batch, last_batch)` pair per PP micro-batch, none in
        flight. PD prefill keeps the chunked request and a prefill already handed
        to transfer."""
        retract_reqs = []
        for running_batch, last_batch in batches:
            retract_reqs += [r for r in running_batch.reqs if not r.finished()]
            if (
                last_batch is not None
                and last_batch.forward_mode.is_extend()
                # A running batch that DP attention converted to extend is
                # last_batch itself; its requests are already listed above.
                and last_batch is not running_batch
                # Skip merge for disagg prefill: completed prefill requests are
                # already in disagg_prefill_transfer_queue. Merging them into
                # running_batch leaks them, since the prefill event loop never
                # calls update_running_batch to clean them up.
                and self.disaggregation_mode != DisaggregationMode.PREFILL
            ):
                retract_reqs += [r for r in last_batch.reqs if not r.finished()]

        # In disagg-PREFILL, keep a live mid-chunk chunked_req rather than retract it:
        # freeing its KV under a live disagg KV-sender crashes move_bootstrapped or
        # sends freed/reused KV to decode. Kept, it resumes prefill after the pause.
        # TODO(disagg-prefill-retract): tear the sender down (abort + release metadata
        # buffer + reset pending_bootstrap) before freeing KV, then retract for real.
        # Until then a weight-update pause leaves stale-weight prefix KV (off-policy).
        if (
            self.chunked_req is not None
            and not self.chunked_req.finished()
            and self.disaggregation_mode != DisaggregationMode.PREFILL
        ):
            retract_reqs.append(self.chunked_req)

        if self.hisparse_coordinator is not None:
            # Only a running loop moves a staged request on;
            # the whole queue, so TP ranks agree.
            retract_reqs += list(self.hisparse_coordinator.ack_staging_queue)

        if self.dllm_config is not None:
            # A dLLM request keeps its row between rounds.
            retract_reqs += [
                r for r in self.dllm_manager.waiting_queue if r.kv.holds_kv
            ]

        if self.disaggregation_mode == DisaggregationMode.DECODE:
            # Transferred requests wait for a slot holding their row and KV;
            # retract them too, so their KV is rebuilt under the new weights.
            retract_reqs += [r for r in self.waiting_queue if r.kv.holds_kv]

        # The chunked, a staged or a dLLM request may also sit in a batch.
        retract_reqs = list(dict.fromkeys(retract_reqs))

        if self.decode_offload_manager is not None:
            # Pending offload copies may still read the device KV that retraction frees,
            # and the paused decode loop never drains them.
            self.decode_offload_manager.drain_before_retraction()
        reqs_to_abort = []
        if retract_reqs:
            # Decode-side retract rebootstraps or aborts, so a host backup would
            # be discarded; non-decode modes never offload.
            reqs_to_abort = retract_all(
                reqs=retract_reqs,
                tree_cache=self.tree_cache,
                request_retirer=self.request_retirer,
                offload_kv=False,
            )
        for running_batch, _ in batches:
            # Empties the batch through filter_batch so a beam tail goes with the reqs.
            running_batch.filter_batch(keep_indices=[])
            running_batch.batch_is_full = False
        # Each request leaves the list it is in as it is aborted or re-queued.
        for req in retract_reqs:
            if req in reqs_to_abort:
                # retract_all recorded the reason and freed any member rows.
                self.request_retirer.abort_retracted(req, reason=req.to_finish)
            elif self.disaggregation_mode == DisaggregationMode.DECODE:
                req.time_stats.set_retract_time()
                self.disagg_decode_prealloc_queue.hold_rebootstrap(req)
            else:
                self._add_request_to_queue(req)

    def _publish_paused_state(self):
        # Surface the paused state to dashboards immediately. The scheduler
        # event loop short-circuits before reaching ``on_idle`` while paused,
        # so without this hop ``gen_throughput`` retains its last non-zero
        # value and KV events are not flushed for the entire pause window
        # (e.g. across a weight update). Zero the gauge, force a one-shot
        # idle log by resetting the rate-limit timestamp, and flush pending
        # KV events.
        self.metrics_reporter.last_gen_throughput = 0.0
        if self.metrics_reporter.current_scheduler_metrics_enabled:
            self.metrics_reporter.metrics_collector.last_log_time = 0.0
            self.metrics_reporter._maybe_log_idle_metrics()
        self.kv_events_publisher.publish_kv_events()

    def continue_generation(self, recv_req: ContinueGenerationReqInput):
        if recv_req.torch_empty_cache:
            before_mb = torch.cuda.memory_reserved() / (1024 * 1024)
            torch.cuda.empty_cache()
            after_mb = torch.cuda.memory_reserved() / (1024 * 1024)
            logger.info(
                f"[continue_generation] torch.cuda.empty_cache() called: "
                f"reserved {before_mb:.1f} MB -> {after_mb:.1f} MB "
                f"(freed {before_mb - after_mb:.1f} MB)"
            )
        # Enqueue any rebootstrap requests that were staged during a
        # retract-mode pause. Deferring until resume keeps the preallocation
        # queue empty during the pause window (so an intervening weight update
        # can flush the cache) and recomputes the prefix KV under the updated
        # weights.
        if (
            self.disaggregation_mode == DisaggregationMode.DECODE
            and self.disagg_decode_prealloc_queue is not None
        ):
            self.disagg_decode_prealloc_queue.enqueue_held_rebootstrap()
        self.pause_state.resume()

    def handle_scale_elastic_ep(
        self, recv_req: ScaleElasticEPReqInput
    ) -> ScaleElasticEPReqOutput:
        """Begin a pending elastic EP scale-up request."""
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        old_ep_size = ElasticEPStateManager.get_effective_ep_size()
        new_ep_size = recv_req.new_ep_size
        max_ep_size = get_parallel().max_world_size

        logger.debug(
            "[Elastic EP][scale] request received: new_ep_size=%d "
            "old_ep_size=%d max_ep_size=%d",
            new_ep_size,
            old_ep_size,
            max_ep_size,
        )

        if new_ep_size <= old_ep_size:
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    f"new_ep_size ({new_ep_size}) must be greater than current "
                    f"effective_ep_size ({old_ep_size})."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
            )
        if new_ep_size > max_ep_size:
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    f"new_ep_size ({new_ep_size}) exceeds --max-ep-size "
                    f"({max_ep_size}). Restart with a larger --max-ep-size."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
            )
        from sglang.srt.elastic_ep.topology import attn_replica_size

        replica_size = attn_replica_size()
        if new_ep_size % replica_size != 0:
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    f"new_ep_size ({new_ep_size}) would admit an incomplete "
                    f"attention replica with size {replica_size}."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
            )
        if ElasticEPStateManager.is_scaling():
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    "A previous scale operation has not completed yet. Wait until "
                    "all pending ranks have joined before issuing another scale."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
                pending_ep_size=ElasticEPStateManager.get_pending_ep_size(),
                scale_phase=ElasticEPStateManager.get_scale_phase(),
            )

        if not ElasticEPStateManager.request_scale(new_ep_size):
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    "Failed to queue elastic EP scale: no elastic state or "
                    "scale already pending."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
                pending_ep_size=ElasticEPStateManager.get_pending_ep_size(),
                scale_phase=ElasticEPStateManager.get_scale_phase(),
            )
        if (eplb_manager := self.tp_worker.model_runner.eplb_manager) is not None:
            eplb_manager.disable_rebalance("elastic EP scale-up is pending")
        logger.debug(
            "[Elastic EP][scale] scale requested: target_ep_size=%d; "
            "waiting for a joining cohort",
            new_ep_size,
        )

        return ScaleElasticEPReqOutput(
            success=True,
            message=f"Scaling initiated from {old_ep_size} to {new_ep_size}",
            old_ep_size=old_ep_size,
            new_ep_size=new_ep_size,
            pending_ep_size=ElasticEPStateManager.get_pending_ep_size(),
            scale_phase=ElasticEPStateManager.get_scale_phase(),
        )

    def load_lora_adapter(
        self, recv_req: LoadLoRAAdapterReqInput
    ) -> LoadLoRAAdapterReqOutput:
        """In-place loading a new lora adapter from disk or huggingface."""

        result = self.tp_worker.load_lora_adapter(recv_req)
        if result.success:
            self.kv_event_lora_names.register(
                lora_id=recv_req.lora_id, lora_name=recv_req.lora_name
            )
        return result

    def load_lora_adapter_from_tensors(
        self, recv_req: LoadLoRAAdapterFromTensorsReqInput
    ) -> LoadLoRAAdapterFromTensorsReqOutput:
        """In-place loading a new lora adapter from serialized tensors."""

        result = self.tp_worker.load_lora_adapter_from_tensors(recv_req)
        if result.success:
            self.kv_event_lora_names.register(
                lora_id=recv_req.lora_id, lora_name=recv_req.lora_name
            )
        return result

    def unload_lora_adapter(
        self, recv_req: UnloadLoRAAdapterReqInput
    ) -> UnloadLoRAAdapterReqOutput:
        """Unload the lora adapter."""

        if self.enable_overlap or get_parallel().pp_size > 1:
            # The unload zeroes the adapter's pool slot on this stream; a step
            # launched before this request may still run that adapter.
            self.schedule_stream.wait_stream(self.forward_stream)
        result = self.tp_worker.unload_lora_adapter(recv_req)
        return result

    def init_weights_send_group_for_remote_instance(
        self, recv_req: InitWeightsSendGroupForRemoteInstanceReqInput
    ):
        """Init the seed and client instance communication group."""
        success, message = self.tp_worker.init_weights_send_group_for_remote_instance(
            recv_req
        )
        return InitWeightsSendGroupForRemoteInstanceReqOutput(
            success=success, message=message
        )

    def send_weights_to_remote_instance(
        self, recv_req: SendWeightsToRemoteInstanceReqInput
    ):
        """Send the seed instance weights to the destination instance."""
        success, message = self.tp_worker.send_weights_to_remote_instance(recv_req)
        return SendWeightsToRemoteInstanceReqOutput(success=success, message=message)

    def slow_down(self, recv_req: SlowDownReqInput):
        t = recv_req.forward_sleep_time
        if t is not None and t <= 0:
            t = None
        self.forward_sleep_time = t
        return SlowDownReqOutput()

    def handle_pd_role_switch(self, recv_req: PdRoleSwitchReqInput):
        return role_switch.handle_pd_role_switch(self, recv_req)

    def _sync_disaggregation_mode_to_subcomponents(self):
        # Push the (possibly flipped) mode into sub-components that cache it.
        # object.__setattr__ because some are frozen dataclasses.
        for name in (
            "invariant_checker",
            "load_inquirer",
            "output_streamer",
            "batch_result_processor",
            "deferred_responses",
        ):
            comp = getattr(self, name, None)
            if comp is not None and hasattr(comp, "disaggregation_mode"):
                object.__setattr__(
                    comp, "disaggregation_mode", self.disaggregation_mode
                )

    def expert_distribution_handle(self, recv_req: ExpertDistributionReq):
        action = recv_req.action
        if action == ExpertDistributionReqType.START_RECORD:
            get_global_expert_distribution_recorder().start_record()
        elif action == ExpertDistributionReqType.STOP_RECORD:
            get_global_expert_distribution_recorder().stop_record()
        elif action == ExpertDistributionReqType.DUMP_RECORD:
            get_global_expert_distribution_recorder().dump_record()
        else:
            raise ValueError(f"Unrecognized ExpertDistributionReq value: {recv_req=}")
        return ExpertDistributionReqOutput()

    def open_session(self, recv_req: OpenSessionReqInput):
        output = self.session_controller.open(recv_req)
        if output.success and self.enable_session_radix_cache:
            self.tree_cache.open_radix_session(recv_req.session_id)
        if (
            get_parallel().pp_rank == 0
            and get_parallel().tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        ):
            return output
        return None

    def close_session(self, recv_req: CloseSessionReqInput):
        if self.enable_session_radix_cache:
            self.tree_cache.release_radix_session(recv_req.session_id)
        if (
            recv_req.session_id in self.session_controller
            or not self.enable_session_radix_cache
        ):
            self.session_controller.close(recv_req)

    def release_uocr_doc(self, recv_req: ReleaseUocrDocReqInput):
        """Free the window a split document retained for its next window."""
        if self.uocr_runtime is not None:
            self.uocr_runtime.release_doc(recv_req.doc_id)

    # 【干什么】空闲时休眠一会儿。
    def maybe_sleep_on_idle(self):
        # 开启了这个功能。
        if self.idle_sleeper is not None:
            # 最多等 1 秒，有新消息会立刻醒来。
            self.idle_sleeper.maybe_sleep()

    # 【干什么】让垃圾回收不再检查现有对象，减少停顿。
    def handle_freeze_gc(self, recv_req: FreezeGCReq):
        """Handle freeze_gc request: freeze scheduler's GC and forward to detokenizer."""
        # 本进程先做。
        freeze_gc("Scheduler", recv_req.gc_threshold)
        # 默认有单独的 detokenizer 进程。
        # The embedded Rust server's detokenizer runs in this process, which is
        # now frozen; no detokenizer process reads the socket.
        if self.rust_server is None:
            # 转发给它，让它也做。
            self.ipc_channels.send_to_detokenizer.send_output(recv_req, recv_req)
        # 没有返回值，不需要回复。
        return None

    # 【干什么】收到退出命令。
    def handle_shutdown(self, recv_req: ShutdownReq):
        # 只改标记。事件循环看到后会自己结束，然后释放资源。
        # Break the event loop; the finally in run_scheduler_process releases resources.
        self.gracefully_exit = True
        # 不需要回复。
        return None

    # 【干什么】另一个 DP 副本要退出了，我也跟着退出。
    # [并发] 各副本每一步都要互相通信。它先走，我就会一直等下去。
    def handle_peer_shutdown(self) -> None:
        # Another attention-DP rank honored a ShutdownReq in this step's MLP-sync
        # gather; leave at the same step boundary as it, before the next gather.
        logger.info("Scheduler exiting with its DP peers: a peer honored ShutdownReq")
        # 改标记。
        self.gracefully_exit = True

    # 【干什么】运行中修改日志级别。
    def configure_logging(self, recv_req: ConfigureLoggingReq):
        # 要改级别。
        if recv_req.log_level is not None:
            # 修改整个进程的日志级别。
            logging.getLogger().setLevel(recv_req.log_level.upper())
        # 默认有单独的 detokenizer 进程。
        # The embedded Rust server's detokenizer runs in this process; no
        # detokenizer process reads the socket (see handle_freeze_gc).
        if self.rust_server is None:
            # 转发给它。
            self.ipc_channels.send_to_detokenizer.send_output(recv_req, recv_req)

    def handle_dumper_control(self, recv_req: DumperControlReqInput):
        from sglang.srt.debug_utils.dumper import dumper

        try:
            response: list = []
            if (
                not torch.distributed.is_initialized()
                or torch.distributed.get_rank() == 0
            ):
                response = dumper._http_manager.handle_request(
                    method=recv_req.method, body=recv_req.body
                )
            self.send_control_output(
                DumperControlReqOutput(success=True, response=response), recv_req
            )
        except Exception as e:
            print(f"[Scheduler] handle_dumper_control error: {e}", flush=True)
            self.send_control_output(
                DumperControlReqOutput(success=False, response=[], error=str(e)),
                recv_req,
            )

    # placeholder for override
    def update_cache_from_scheduler(
        self, schedule_batch: ScheduleBatch, batch_result: GenerationBatchResult
    ):
        pass


# 【干什么】进入主循环。普通情况直接转到 _dispatch_event_loop_once。
# [略过] enable_pd_role_switch：允许运行中切换 prefill / decode 角色，
#        所以外面要再包一层。
def dispatch_event_loop(scheduler: Scheduler):
    # 默认是 False。
    if scheduler.server_args.enable_pd_role_switch:
        # 由它在外面套一层循环：每次切换角色后，重新选一个主循环。
        return role_switch.run_event_loop_supervisor(
            # 调度器对象。
            scheduler,
            # 切换后要重新调用的函数。
            _dispatch_event_loop_once,
        )
    # 普通情况，直接选循环并进入。
    return _dispatch_event_loop_once(scheduler)


# 【干什么】按运行模式，选一个主循环跑进去。
# 【何时被调用】模型加载完，Scheduler.run_event_loop 调用一次。
# 【副作用】不返回：选中的循环会一直转，直到服务关闭。
#
# [图] 选哪个循环（普通部署只看第一行）：
#
#   mode             pp_size > 1      overlap on (default)     overlap off
#   ---------------  ---------------  -----------------------  -----------------
#   NULL             event_loop_pp    event_loop_overlap       event_loop_normal
#   PREFILL          ..._pp_disagg_   ..._overlap_disagg_      ..._normal_disagg_
#   DECODE           ..._pp_disagg_   ..._overlap_disagg_      ..._normal_disagg_
#
#   NULL = prefill 和 decode 在同一个进程里做；PREFILL / DECODE = PD 分离的两端
#
# [坑] 默认跑的是 event_loop_overlap，不是 event_loop_normal。
#      在 normal 里加日志却没有输出，多半是这个原因。
def _dispatch_event_loop_once(scheduler: Scheduler):
    # 两个开关先复位，由选中的循环按需要打开。
    # 让循环在等待 GPU 结果期间也去收新请求。由 PD 的 prefill 循环决定是否打开。
    # A PD role switch can select a different loop on the same scheduler.
    scheduler.enable_continuous_input_polling = False
    # 跳过"即将因长度结束"的请求，不再为它多算一步。由重叠循环打开。
    scheduler.enable_skip_finishing_decode = False
    # 读出当前模式：普通、prefill 端或 decode 端。
    disaggregation_mode: DisaggregationMode = scheduler.disaggregation_mode
    # 普通部署。先判断 PP：流水线并行有自己的循环，同时管理多个在途的批次。
    if disaggregation_mode == DisaggregationMode.NULL:
        # 多段流水线。
        if get_parallel().pp_size > 1:
            # 流水线循环，阶段 11 再看。
            scheduler.event_loop_pp()
        # [略过] 苹果芯片的重叠模式。
        elif scheduler.enable_overlap_mlx:
            # MLX 专用循环。
            scheduler.event_loop_overlap_mlx()
        # 默认走这里。
        elif scheduler.enable_overlap:
            # 重叠调度：GPU 算这一步的同时，CPU 准备下一步。阶段 10 细讲。
            scheduler.event_loop_overlap()
        else:
            # 关闭重叠时的普通循环：一步一步来，最像 nano-vllm。阶段 2 先读它。
            scheduler.event_loop_normal()
    # [略过] PD 分离，阶段 12 再看。
    elif disaggregation_mode == DisaggregationMode.PREFILL:
        # prefill 端，流水线并行。
        if get_parallel().pp_size > 1:
            # 对应的循环。
            scheduler.event_loop_pp_disagg_prefill()
        # prefill 端，重叠调度。
        elif scheduler.enable_overlap:
            # 对应的循环。
            scheduler.event_loop_overlap_disagg_prefill()
        else:
            # prefill 端，普通循环。
            scheduler.event_loop_normal_disagg_prefill()
    # decode 端，同样分三种。
    elif disaggregation_mode == DisaggregationMode.DECODE:
        # 流水线并行。
        if get_parallel().pp_size > 1:
            # 对应的循环。
            scheduler.event_loop_pp_disagg_decode()
        # 重叠调度。
        elif scheduler.enable_overlap:
            # 对应的循环。
            scheduler.event_loop_overlap_disagg_decode()
        else:
            # 普通循环。
            scheduler.event_loop_normal_disagg_decode()


# 【干什么】确定自己是第几份 DP 副本。没开 DP 时返回 None。
def resolve_spawn_dp_rank(dp_rank: Optional[int]) -> Optional[int]:
    """Resolve the launcher DP rank, falling back to ``SGLANG_DP_RANK``."""
    # 启动者没有指定，但环境变量里有，
    if dp_rank is None and "SGLANG_DP_RANK" in os.environ:
        # 就用环境变量的值。
        return int(os.environ["SGLANG_DP_RANK"])
    # 否则原样返回，没有 DP 时就是 None。
    return dp_rank


# 【干什么】进程级的杂事：进程名、日志前缀、绑 CPU 核。
# 看日志时，每行开头的 "DP0 TP1" 之类的前缀就是这里拼出来的，用来区分是哪张卡。
# [坑] kill_itself_when_parent_died：父进程死了自己也退出，否则会留下占着显存的孤儿进程。
def configure_scheduler_process(
    server_args: ServerArgs,
    # 用哪张 GPU，绑定 CPU 时要用。
    gpu_id: int,
    # 以下三个只影响显示的编号，不影响实际运行。
    display_tp_rank: Optional[int] = None,
    display_dp_rank: Optional[int] = None,
    display_moe_ep_rank: Optional[int] = None,
) -> None:
    """Configure scheduler worker logging and process title.

    Runs after `publish`, so every rank it labels the process with comes from
    the context. display_* ranks are cosmetic; runtime ranks stay local.
    """
    # 父进程一死，操作系统就会杀掉自己，避免变成占着显存的孤儿。
    kill_itself_when_parent_died()
    # [略过] Rust 服务模式。
    if envs.SGLANG_RUST_SERVER.get():
        # 抢先接管 SIGTERM，防止后面编译内核时被别的库改掉处理方式。
        claim_sigterm_before_compiles()

    # 读取并行配置。
    # Generate the logger prefix
    parallel = get_parallel()
    # 要显示的 DP 编号：调用者指定了就用指定的，否则用实际的。
    shown_dp = display_dp_rank if display_dp_rank is not None else parallel.dp_rank
    # 要显示的 TP 编号。
    shown_tp = display_tp_rank if display_tp_rank is not None else parallel.tp_rank
    # 要显示的专家并行编号。
    shown_moe_ep = (
        # 规则相同。
        display_moe_ep_rank if display_moe_ep_rank is not None else parallel.moe_ep_rank
    )

    # 从空字符串开始，只加上用得到的部分。
    prefix = ""
    # 有 DP 编号，
    if shown_dp is not None:
        # 就加上 " DP0" 这样的一段。
        prefix += f" DP{shown_dp}"
    # 多段流水线，
    if parallel.pp_size > 1:
        # 加上段编号。
        prefix += f" PP{parallel.pp_rank}"
    # [略过] 上下文并行，
    if parallel.attn_cp_size > 1:
        # 加上它的编号。
        prefix += f" ATTN_CP{parallel.attn_cp_rank}"
    # [略过] MoE 层的数据并行，
    if parallel.moe_dp_size > 1:
        # 加上它的编号。
        prefix += f" MOE_DP{parallel.moe_dp_rank}"
    # 多张卡做张量并行，
    if parallel.tp_size > 1:
        # 加上 " TP1" 这样的一段。
        prefix += f" TP{shown_tp}"
    # [略过] 专家并行，
    if parallel.ep_size > 1:
        # 加上它的编号。
        prefix += f" EP{shown_moe_ep}"

    # 改进程名。用 ps 或 nvidia-smi 能看到 sglang::scheduler_TP0。
    # Config the process
    setproctitle.setproctitle(f"sglang::scheduler{prefix.replace(' ', '_')}")
    # 进程因段错误等崩溃时，自动打印 Python 调用栈。
    faulthandler.enable()

    # 把前缀和进程号加到每行日志前面。
    # The PID suffix is parsed by debug_utils/log_parser.py; keep them in sync.
    configure_logger(server_args, prefix=f"{prefix} PID%(process)d")
    # 关掉其他库的零碎日志。
    suppress_other_loggers()

    # 用户要求绑核时才做，默认不绑。
    # Set cpu affinity to this gpu process
    if envs.SGLANG_SET_CPU_AFFINITY.get():
        # 让进程固定在离这张 GPU 近的 CPU 核上运行。
        set_gpu_proc_affinity(gpu_id)
    # 默认为 True，绑定在启动子进程时已经完成；关掉它才走这里的旧办法。
    if not envs.SGLANG_NUMA_BIND_V2.get():
        # 查出这张 GPU 离哪个内存节点最近。
        numa_node = get_numa_node_if_available(server_args, gpu_id)
        # 查得到才绑。
        if numa_node is not None:
            # 绑定到该节点，减少跨节点访问内存。
            numa_bind_to_node(numa_node)


# 【干什么】Scheduler 子进程的入口函数。
# 【何时被调用】engine.py 的 _launch_scheduler_processes 为每张卡启动一个进程，
#   进程一启动就执行它。
# 【输入 / 输出】gpu_id / tp_rank / pp_rank 说明"我是哪张卡、第几份切片"；
#   pipe_writer 用来向父进程汇报"我好了"。
# 【副作用】加载模型、占用显存；一直运行到服务关闭。
#
# [图]
#   publish config --> Scheduler(...)  --> pipe_writer.send("ready")
#                      load weights                 |
#                      allocate KV pool             v
#                      capture CUDA graphs    run_event_loop()  (never returns
#                                                                until shutdown)
#
# [对照 nano-vllm] 相当于 ModelRunner 子进程的入口。
#   区别：nano-vllm 的子进程进入 loop() 后等 rank 0 从共享内存发指令；
#   这里进入的是完整的调度循环。
def run_scheduler_process(
    # 用户的启动参数，从父进程复制过来。
    server_args: ServerArgs,
    # 各条通信链路的地址。
    port_args: PortArgs,
    # 用哪张 GPU。
    gpu_id: int,
    # 张量并行编号，决定加载权重的哪一片。
    tp_rank: int,
    # 流水线编号，决定负责哪几层。
    pp_rank: int,
    # 第几份 DP 副本，没有 DP 时为 None。
    dp_rank: Optional[int],
    # 管道写端，用来汇报就绪。
    pipe_writer,
    # 以下三个只用于日志显示。
    display_tp_rank: Optional[int] = None,
    display_dp_rank: Optional[int] = None,
    display_moe_ep_rank: Optional[int] = None,
):
    # 第 1 段：在本进程里建立配置。
    # 父进程 publish 过的内容带不过来，必须重新做一遍，并补上"我是哪个 rank"。
    # 插件不会从父进程带过来，要重新加载。
    # Load plugins so hooks can override Scheduler and its dependencies.
    load_plugins()
    # 确定 DP 编号。
    dp_rank = resolve_spawn_dp_rank(dp_rank)
    # 在本进程发布配置，之后 get_schedule() 等才能用。
    # Placement is needed before publish(): TP/PP select a WORLD rank;
    # ordinary DP replicas have separate WORLDs and need an explicit DP rank.
    publish(
        # 启动参数。
        server_args,
        # 本进程的角色是 scheduler。
        role="scheduler",
        # 告诉配置系统"我是谁"。
        ranks=SpawnRanks(
            # 由 tp_rank 和 pp_rank 算出全局编号。
            # [例] tp_size=2：pp_rank=1, tp_rank=0 → 全局编号 2。
            world_rank=spawn_world_rank(server_args, tp_rank=tp_rank, pp_rank=pp_rank),
            # 第几份副本。
            dp_rank=dp_rank,
            # 用哪张卡。
            gpu_id=gpu_id,
        ),
    )
    # 第 2 段：进程名、日志前缀等杂事。
    # 设置进程名、日志前缀、绑核。
    configure_scheduler_process(
        # 启动参数。
        server_args,
        # GPU 编号。
        gpu_id,
        # 显示用的编号，下同。
        display_tp_rank=display_tp_rank,
        display_dp_rank=display_dp_rank,
        display_moe_ep_rank=display_moe_ep_rank,
    )
    # 记下父进程，崩溃时要给它发信号。
    parent_process = psutil.Process().parent()

    # [略过] 链路追踪，默认不开。
    # 默认不开。
    # Set up tracing
    if get_observability().enable_trace:
        # 初始化追踪组件。
        process_tracing_init(
            # 数据发到哪里。
            get_observability().otlp_traces_endpoint,
            # 服务名。
            get_observability().otlp_service_name,
            # 追踪哪些模块。
            trace_modules=get_observability().trace_modules,
        )
        # 线程在追踪图里的名字。
        thread_label = "Scheduler"
        # PD 分离的 prefill 端。
        if get_disagg().disaggregation_mode == "prefill":
            # 换个名字以便区分。
            thread_label = "Prefill Scheduler"
        # PD 分离的 decode 端。
        elif get_disagg().disaggregation_mode == "decode":
            # 换个名字以便区分。
            thread_label = "Decode Scheduler"
        # 登记名字和各种编号。
        trace_set_thread_info(thread_label, tp_rank, dp_rank, pp_rank)

    # 第 3 段：建调度器 → 汇报就绪 → 进入循环。
    # 先设为 None：如果构造失败，下面的清理代码才能判断"还没建好"。
    # Create a scheduler and run the event loop
    scheduler = None
    # 记录是否出过异常，决定最后的退出码。
    hit_exception = False
    try:
        # 最慢的一步：加载权重、开辟 KV 池、录制 CUDA graph 都在这里面。
        scheduler = Scheduler(server_args, port_args)

        # [并发] 父进程正在 _wait_for_scheduler_ready 里等这条消息。
        #        必须在进入循环之前发，因为循环不会返回。
        # 内容包括 "status": "ready"、最大输入长度、KV 总容量等。
        # Send initialization info back to the parent process
        pipe_writer.send(scheduler.get_init_info())

        # 进入调度循环，一直停在这里，直到收到关闭命令。
        # Run the event loop (blocks until a ShutdownReq sets gracefully_exit)
        scheduler.run_event_loop()

    # 第 4 段：崩溃处理。
    # 一张卡出错，其他卡会卡在多卡通信里等它，所以要通知父进程把整组进程都关掉。
    except Exception:
        logger.error(f"Scheduler hit an exception: {traceback.format_exc()}")
        # 记下来，最后要用非 0 退出码。
        hit_exception = True
        # 调度器已经建好才有请求可保存。
        if scheduler is not None:
            # [略过] 仅 Rust 服务模式：把正在处理的请求写进文件，方便复现问题。
            scheduler.dump_requests_before_crash()
        # 通知父进程：我崩了。父进程收到后会关闭整个引擎。
        parent_process.send_signal(signal.SIGQUIT)
        # 默认为 False，要用户自己打开。
        # Opt-in: SIGKILL the pgroup so sibling ranks don't spew thousands
        # of NCCL/TCPStore tracebacks before they finally die.
        if envs.SGLANG_KILLPG_ON_SCHEDULER_EXCEPTION.get():
            try:
                # 直接杀掉整个进程组，避免其他卡刷出大量无用的报错。
                os.killpg(os.getpgrp(), signal.SIGKILL)
            # 杀不掉也没关系，
            except Exception:
                # 忽略即可，父进程还会再清理一遍。
                pass
    finally:
        # 第 5 段：退出前的清理。正常退出和崩溃都会走到。
        # 调度器没建好就没有东西要清理。
        if scheduler is not None:
            # [略过] 关闭性能指标的发送线程，把剩余数据发完。
            # FPM has a background ZMQ publisher thread that needs explicit
            # teardown to flush queued metrics and close the socket cleanly.
            scheduler.metrics_reporter._shutdown_fpm()
            # [略过] 如果有"异步把结果从 GPU 搬到 CPU"的线程，
            # Stop the async D2H copy worker thread if any.
            if scheduler.async_d2h_worker is not None:
                # 就停掉它。
                scheduler.async_d2h_worker.shutdown()
                # 清空引用。
                scheduler.async_d2h_worker = None
            # 只有正常关闭才做下面几步。崩溃时 GPU 可能已经卡死，再去操作会跟着卡住。
            # Graceful path only: on the exception path the GPU may be wedged
            # and the synchronize() in destroy() could itself hang.
            if scheduler.gracefully_exit:
                # 释放 CPU 侧的资源，例如锁页内存。
                scheduler.release_host_resources()
                # [略过] 释放 AMD 多机通信占用的空间。
                close_custom_all_reduce()
                # 断开多卡通信。必须最后做，因为前面的步骤可能还要用。
                # Last: anything above may still need a working communicator.
                abort_distributed_environment()

    # 出过异常，
    # SubprocessWatchdog treats exit code 0 as a clean shutdown, so a crash must not exit 0.
    if hit_exception:
        # 就以 1 退出。看门狗会把 0 当作正常关闭。
        sys.exit(1)
