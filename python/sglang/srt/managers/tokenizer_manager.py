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
# 【这个文件管什么】请求的"前台"：分词、发给调度器、等结果、返回给用户。
# 【在全局的位置】HTTP / Engine → TokenizerManager → Scheduler
#                                        ↑______ DetokenizerManager ______|
# 【对照 nano-vllm】对应 LLMEngine.add_request() 里的分词，加上 generate() 里收集结果。
#   最大的不同：它是异步的（asyncio），几百个请求可以同时在等，互不阻塞。
# 【建议阅读顺序】ReqState → TokenizerManager.generate_request → _send_one_request
#   → _stream_one_response → handle_loop → _handle_batch_output
# 【第一遍可跳过】多模态、LoRA、权重更新、指标统计、请求转储
#
# [图] 两个协程靠 rid_to_state 配合：
#
#   generate_request (one per request)       handle_loop (only one)
#     create ReqState                          recv BatchStrOutput
#     send to scheduler                        for each rid:
#     await state.event  <---- event.set() ----  state.out_list.append(...)
#     yield result
# ============================================================
"""TokenizerManager is a process that tokenizes the text."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import gc
import json
import logging
import os
import pickle
import signal
import socket
import sys
import threading
import time
import traceback
from array import array
from collections import deque
from contextlib import nullcontext
from datetime import datetime
from enum import Enum
from http import HTTPStatus
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
    Type,
    Union,
)

import fastapi
import numpy as np
import pybase64
import torch
import uvloop
import zmq
import zmq.asyncio
from fastapi import BackgroundTasks

from sglang.srt.beam_search.output import (
    build_beam_search_out,
    try_build_beam_search_out_dict,
)
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.encoder.receiver import create_mm_receiver
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.elastic_ep.topology import (
    attn_replica_size,
    physical_ep_size_to_dp_size,
)
from sglang.srt.environ import envs
from sglang.srt.hf_transformers import (
    get_processor,
    get_tokenizer,
    get_tokenizer_from_processor,
)
from sglang.srt.kv_canary.canary_info.tokenizer_manager_hook import (
    CanaryInfoTokenizerManagerHook,
    ReqStateCanaryInfo,
)
from sglang.srt.layers.joint_schema_head import (
    max_joint_prompt_tokens,
    parse_decision_layout,
)
from sglang.srt.lora.lora_registry import LoRARef, LoRARegistry
from sglang.srt.managers.async_dynamic_batch_tokenizer import AsyncDynamicbatchTokenizer
from sglang.srt.managers.disagg_service import start_disagg_service
from sglang.srt.managers.embed_types import (
    PositionalEmbeds,
    validate_positional_embed_overrides,
)
from sglang.srt.managers.io_struct import (
    AbortReq,
    ActiveRanksOutput,
    BaseBatchReq,
    BaseReq,
    BatchEmbeddingOutput,
    BatchStrOutput,
    BatchTokenIDOutput,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    ConfigureLoggingReq,
    ContinueGenerationReqInput,
    ElasticScaleUpdateReq,
    EmbeddingReqInput,
    EncoderDispatchErrorReq,
    FreezeGCReq,
    GenerateReqInput,
    HealthCheckOutput,
    LoadLoRAAdapterReqInput,
    OpenSessionReqOutput,
    PauseContinueBroadcastReq,
    PauseGenerationReqInput,
    RequestOutputStats,
    ScaleElasticEPReqInput,
    ScaleElasticEPReqOutput,
    SessionParams,
    ShutdownReq,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    TokenizerWorkerRegistrationReq,
    UpdateWeightFromDiskReqInput,
    UpdateWeightFromDiskReqOutput,
    async_sock_recv,
    async_sock_send,
    build_flat_top_logprobs_arrays,
    flat_top_logprobs_layout,
    row_output_ids,
    sock_send,
    unwrap_from_pickle,
)
from sglang.srt.managers.load_snapshot import create_load_snapshot_reader
from sglang.srt.managers.mm_utils import wrap_shm_features
from sglang.srt.managers.multimodal_processor import get_mm_processor, import_processors
from sglang.srt.managers.positional_embeds_transport import PositionalEmbedsTransport
from sglang.srt.managers.req_types import (
    get_request_return_hidden_states_mode,
)
from sglang.srt.managers.scheduler_input_blocker import input_blocker_guard_region
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.managers.tokenizer_manager_score_mixin import TokenizerManagerScoreMixin
from sglang.srt.managers.utils import (
    compute_num_reserved_tokens,
    is_health_check_generate_req,
)
from sglang.srt.mem_cache.events import attach_mm_routing_labels
from sglang.srt.model_executor.forward_batch_info import (
    get_server_return_hidden_states_mode,
)
from sglang.srt.multimodal.mm_utils import has_valid_data
from sglang.srt.multimodal.token_space_mm_process.registry import (
    register_token_space_models,
)
from sglang.srt.multimodal.transport import determine_tensor_transport_mode
from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy
from sglang.srt.multimodal.transport.cuda_vmm import CudaVmmFeatureTransport
from sglang.srt.observability.cpu_monitor import start_cpu_monitor_thread
from sglang.srt.observability.metrics_collector import (
    STAT_LOGGER_ROLE_TOKENIZER,
    TokenizerMetricsCollector,
    resolve_collector_class,
    tokenizer_metric_labels,
)
from sglang.srt.observability.req_time_stats import (
    APIServerReqTimeStats,
    SchedulerOutputTimeStats,
    convert_realtime_to_time,
    convert_time_to_realtime,
    real_time,
    set_time_batch,
)
from sglang.srt.observability.request_dump import (
    build_request_dump,
    save_request_dump,
    write_crash_dump,
)
from sglang.srt.observability.request_logger import RequestLogger
from sglang.srt.observability.request_metrics_exporter import (
    RequestMetricsExporterManager,
)
from sglang.srt.observability.trace import SpanAttributes, extract_trace_headers
from sglang.srt.runtime_context import (
    assert_published,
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
    get_platform,
    get_schedule,
    get_serving,
    get_spec,
)
from sglang.srt.sampling.custom_logit_processor import (
    UOCR_PAGE_GUARD_PROCESSOR,
    supports_sampling_mask,
)
from sglang.srt.sampling.sampling_mask import SamplingMaskChunk
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.watermarking.core import (
    resolve_watermark_request,
)
from sglang.srt.server_args import (
    PortArgs,
    ServerArgs,
    redact_server_args_secrets,
)
from sglang.srt.speculative.dfly_validation import resolve_hy4_dfly_sampling_defaults
from sglang.srt.speculative.spec_decoding_metrics import (
    populate_spec_info,
)
from sglang.srt.utils import (
    configure_gc_logging,
    freeze_gc,
    get_bool_env_var,
    get_or_create_event_loop,
    kill_process_tree,
    print_warning_once,
)
from sglang.srt.utils.aio_rwlock import RWLock
from sglang.srt.utils.common import TypeBasedDispatcher
from sglang.srt.utils.cudacore_pyspy_dump_utils import (
    collect_scheduler_processes,
    pyspy_dump_schedulers,
    trigger_cuda_user_coredump,
)
from sglang.srt.utils.network import get_zmq_socket
from sglang.srt.utils.watchdog import Watchdog
from sglang.srt.utils.weight_versions import (
    add_weight_versions_to_meta_info,
    weight_version_spans_to_json,
)

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())

_REQUEST_STATE_WAIT_TIMEOUT = envs.SGLANG_REQUEST_STATE_WAIT_TIMEOUT.get()

logger = logging.getLogger(__name__)


# [略过] 【干什么】检查水印设置。水印：在输出里藏一个肉眼看不出、但能检测的标记。
def _validate_watermark_request(sampling_params: SamplingParams) -> None:
    # 请求自己的水印设置。
    watermark = sampling_params.watermark
    # 服务端和水印有关的配置。
    features = get_exec().features
    # 两边合并，得出最终是否开启。前两个返回值用不到，用 _ 丢掉。
    _, _, enabled = resolve_watermark_request(
        watermark,
        server_enabled=features.enable_watermark,
        default_key=features.watermark_key,
        default_context_window=features.watermark_context_window,
        default_enabled=features.watermark_default_enabled,
        enforce_all=features.watermark_enforce_all,
    )
    # 开了水印，又用了 beam search。
    if enabled and (sampling_params.beam_width or 1) > 1:
        # 两者不能同时用。
        raise ValueError("beam search is not supported with watermarking")


# [略过] 【干什么】编码器没有送回图片特征时，明确报错。
def _reject_missing_dispatched_encoder_embedding(request_obj, mm_inputs):
    """Do not silently turn a failed EPD request into local vision work."""
    # EPD 相关的配置。EPD：编码、prefill、decode 分别放在不同的机器上。
    disagg = get_disagg()
    # 四个条件同时成立，说明本来该有特征却没有拿到。
    if (
        mm_inputs is None
        and disagg.language_only
        and disagg.encoder_transfer_backend == "zmq_to_tokenizer"
        and request_obj.need_wait_for_mm_inputs
    ):
        # 返回 503，表示服务暂时不可用。
        raise fastapi.HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail=(
                "The encoder did not return multimodal embeddings. "
                "The request was not run locally in language-only mode."
            ),
        )


_INCREMENTAL_STREAMING_META_INFO_KEYS = (
    "output_token_logprobs",
    "output_top_logprobs",
    "output_token_ids_logprobs",
    "output_token_sampling_mask",
    "output_token_sampling_logprobs",
)


# 【一句话】一个请求在主进程里的"取件柜"：结果放进来，再按铃通知等待的人。
# 【谁创建，活多久】_init_req_state 创建；请求结束后从 rid_to_state 里删掉。
# 【关键字段】
#   out_list   还没取走的结果
#   event      铃：有新结果时 set()，取走后 clear()
#   finished   请求是否已结束
#   obj        用户的原始请求
#   text / output_ids  累计到目前的全部输出
# [对照 nano-vllm] nano-vllm 不需要它：generate() 是同步的，自己一步步跑到结束。
@dataclasses.dataclass
class ReqState:
    """Store the state a request."""

    # 还没被取走的结果，每个元素是一个字典。
    out_list: List[Dict[Any, Any]]
    # 请求是否已经结束。
    finished: bool
    # 铃：有新结果时按响，等待的协程就会醒来。
    event: asyncio.Event
    # 用户的原始请求。
    obj: Union[GenerateReqInput, EmbeddingReqInput]

    # [略过] 各个时间点的记录，用来算延迟指标。
    # For performance metrics
    time_stats: APIServerReqTimeStats
    # 上一次统计时的输出 token 数，用来算每个 token 的间隔。
    last_completion_tokens: int = 1
    # 调度器最近一次发来的统计信息。它不是每次都发，所以要存下来。
    # The latest stats the scheduler sent; see RequestOutputStats for when.
    request_stats: Optional[RequestOutputStats] = None
    # 首 token 延迟是否已经记录过，避免重复统计。
    ttft_observed: bool = False

    # 是否已经发给调度器。
    dispatched: bool = False
    # 是否已经要求取消。
    abort_sent: bool = False
    # 是否正停在"引擎暂停"的门口等待。
    # Held at generate_request's pause gate; an abort_all leaves it to run
    # after the pause.
    waiting_at_pause_gate: bool = False

    # LoRA 的占用是否已经归还，避免归还两次。
    # Prevent duplicate releases after completion or ownership transfer.
    lora_released: bool = False

    # 增量输出时，已经发给用户多少个 token。
    # For streaming output
    last_output_offset: int = 0

    # 已经拼好的文本。
    # Accumulate text lazily so incremental streaming can emit the incoming
    # delta directly without rebuilding the full output prefix.
    text: str = ""
    # 还没拼进去的小段文本。
    text_chunks: List[str] = dataclasses.field(default_factory=list)

    # 新文本先攒成小段，要用时才拼起来。每来一个 token 就拼一次完整字符串，
    # 总开销会随输出长度平方增长。
    # 【干什么】追加一段新文本，只放进列表，不拼接。
    def append_text(self, chunk: str):
        # 空字符串没必要存。
        if chunk:
            # 记下这一小段。
            self.text_chunks.append(chunk)

    # 【干什么】需要完整文本时才拼接。
    def get_text(self) -> str:
        # 有没拼的小段，
        if self.text_chunks:
            # 一次性拼到后面。
            self.text += "".join(self.text_chunks)
            # 清空，避免下次重复拼。
            self.text_chunks.clear()
        # 返回完整文本。
        return self.text

    # 【干什么】更新统计信息。调度器这次没发，就沿用上一次的。
    def update_request_stats(
        self, request_stats: Optional[List[Optional[RequestOutputStats]]], i: int
    ) -> Optional[RequestOutputStats]:
        """Store row i's new request stats, if any; return the latest received,
        None before any."""
        # 整批都没有统计信息，或者这一行没有，就跳过。
        if (
            # 整批里至少有一行带了，
            request_stats is not None
            # 并且这一行带了。:= 是边取值边赋值。
            and (new_request_stats := request_stats[i]) is not None
        ):
            # 存下最新的一份。
            self.request_stats = new_request_stats
        # 返回手里最新的；从没收到过时是 None。
        return self.request_stats

    # [略过] 崩溃时，把已经生成的内容保存到文件里用。
    def get_crash_dump_output(self) -> Dict[Any, Any]:
        # 准备一个空字典。
        out = {}
        # 有文本，
        if self.text or self.text_chunks:
            # 就放进去。
            out["text"] = self.get_text()
        # 有 token，
        if self.output_ids:
            # 也放进去。复制一份，免得之后被改动。
            out["output_ids"] = self.output_ids.copy()
        # 返回收集到的内容。
        return out

    # 累计的全部输出 token。每收到一批就往后加。
    # For incremental state update.
    # TODO(lianmin): do not initialize some lists if not needed.
    output_ids: List[int] = dataclasses.field(default_factory=list)
    # [略过] 检查 KV 缓存是否出错的调试信息。
    canary_info: Optional[ReqStateCanaryInfo] = None
    # 以下是 logprob（每个 token 的对数概率），用户要求时才有内容。
    # 命名规则：input = prompt 部分，output = 生成部分；val = 概率值，idx = token id。
    input_token_logprobs_val: List[float] = dataclasses.field(default_factory=list)
    # prompt 部分的 token id。
    input_token_logprobs_idx: List[int] = dataclasses.field(default_factory=list)
    # 生成部分的概率值。
    output_token_logprobs_val: List[float] = dataclasses.field(default_factory=list)
    # 生成部分的 token id。
    output_token_logprobs_idx: List[int] = dataclasses.field(default_factory=list)
    # top 系列：每个位置概率最高的几个 token。这是 prompt 部分的概率值。
    input_top_logprobs_val: List[List[float]] = dataclasses.field(default_factory=list)
    # prompt 部分的 token id。
    input_top_logprobs_idx: List[List[int]] = dataclasses.field(default_factory=list)
    # 生成部分的概率值。
    output_top_logprobs_val: List[List[float]] = dataclasses.field(default_factory=list)
    # 生成部分的 token id。
    output_top_logprobs_idx: List[List[int]] = dataclasses.field(default_factory=list)
    # token_ids 系列：用户指定的那几个 token 的概率。这是 prompt 部分的值。
    input_token_ids_logprobs_val: List = dataclasses.field(default_factory=list)
    # prompt 部分的 token id。
    input_token_ids_logprobs_idx: List = dataclasses.field(default_factory=list)
    # 生成部分的值。
    output_token_ids_logprobs_val: List = dataclasses.field(default_factory=list)
    # 生成部分的 token id。
    output_token_ids_logprobs_idx: List = dataclasses.field(default_factory=list)
    # [略过] 采样时每一步的候选 token。
    output_token_sampling_mask: List[List[int]] = dataclasses.field(
        default_factory=list
    )
    # [略过] 这些候选 token 的概率。
    output_token_sampling_logprobs: List[Union[float, List[float]]] = dataclasses.field(
        default_factory=list
    )
    # [略过] 同样的信息，用压平的格式存放。
    output_token_sampling_mask_chunks: List[SamplingMaskChunk] = dataclasses.field(
        default_factory=list
    )

    # [略过] 压平格式的结果缓存，避免每次重新拼。
    # Cached flat-format prompt top logprob fields; rebuilt only when more
    # prefill chunks arrive, so streaming decode chunks reuse the payload.
    input_top_logprobs_flat_fields: Optional[Dict[str, Any]] = None
    # 缓存对应多少行，用来判断是否过期。-1 表示还没有。
    input_top_logprobs_flat_num_rows: int = -1
    # [略过] 调度器已经拼好的压平数组。
    # Scheduler-assembled flat arrays (val float32 [rows, k], idx int32
    # [rows, k], null_prefix), sent once at prefill completion. When present,
    # the nested input_top_logprobs_val/idx above stay empty.
    input_top_logprobs_scheduler_flat: Optional[Tuple[np.ndarray, np.ndarray, int]] = (
        None
    )

    # 以下是加上了文本、可以直接返回给用户的 logprob。这是 prompt 部分。
    # For detokenized logprobs
    input_token_logprobs: List[Any] = dataclasses.field(default_factory=list)
    # 生成部分。
    output_token_logprobs: List[Any] = dataclasses.field(default_factory=list)
    # prompt 部分，每个位置的前几名。
    input_top_logprobs: List[Any] = dataclasses.field(default_factory=list)
    # 生成部分，每个位置的前几名。
    output_top_logprobs: List[Any] = dataclasses.field(default_factory=list)
    # prompt 部分，用户指定的 token。
    input_token_ids_logprobs: List[Any] = dataclasses.field(default_factory=list)
    # 生成部分，用户指定的 token。
    output_token_ids_logprobs: List[Any] = dataclasses.field(default_factory=list)
    # [略过] 自定义附加信息，累计存放。
    customized_info_accumulated: Dict[str, List[Any]] = dataclasses.field(
        default_factory=dict
    )
    # [略过] 其中哪些已经写进返回结果。
    # Accumulated keys written to meta_info. Cumulative streams re-report only
    # these, so a subclass can accumulate values it keeps out of responses.
    customized_info_reported_keys: Set[str] = dataclasses.field(default_factory=set)

    # 用户要求返回 prompt 的 token id 时，存在这里。
    # For return_prompt_token_ids: stores prompt token IDs captured after tokenization
    prompt_token_ids: Optional[List[int]] = None


# 【干什么】流式返回时，把"累计的附加信息"裁成"只有这一段的"。
# [例] 已发过 3 个 token，现在共 5 个：logprob 列表只留最后 2 项。
def _slice_streaming_output_meta_info(
    # 要修改的信息，直接在原对象上改。
    meta_info: Dict[Any, Any],
    # 上次已经发到第几个 token。
    last_output_offset: int,
    # 用户自定义的、也需要裁剪的字段名。
    customized_info_keys: Optional[Iterable[str]] = None,
) -> None:
    """Align output-side metadata with the current incremental streaming chunk."""
    # 内置的、每个 token 一项的字段名。
    streaming_meta_info_keys = set(_INCREMENTAL_STREAMING_META_INFO_KEYS)
    # 有自定义字段。
    if customized_info_keys is not None:
        # 也加进来。
        streaming_meta_info_keys.update(customized_info_keys)
    # & 取交集：只处理确实存在的字段。
    for key in meta_info.keys() & streaming_meta_info_keys:
        # 只留新增的部分。
        meta_info[key] = meta_info[key][last_output_offset:]


# 【干什么】把"每个位置前 k 名"的嵌套列表压平成一维，体积更小，解析更快。
# [例] [[a,b],[c,d]] → [a,b,c,d]，再附上形状 [2, 2]。
# 怎么读：b64=True 时交给下一个函数；否则直接在这里压平。
def _build_flat_top_logprobs_fields(
    # "input" 或 "output"，决定字段名的前缀。
    side: str,
    # 概率值，每个位置一行。
    top_logprobs_val: List[Optional[List[float]]],
    # 对应的 token id。
    top_logprobs_idx: List[Optional[List[int]]],
    # 每个位置有几名。
    top_logprobs_num: int,
    # 是否转成 base64 文本。
    return_b64: bool = False,
) -> Dict[str, Any]:
    """Build the flat raw top logprob response fields under `{side}_top_logprobs_*`
    keys, where side is "input" (prompt) or "output".

    `{side}_top_logprobs_shape` is the literal [rows, k] shape of the flat
    arrays. The leading null positions (counted by
    `{side}_top_logprobs_null_prefix`) precede the arrays, so covered position
    i, entry j lives at flat[(i - null_prefix) * k + j] and the covered range
    spans null_prefix + rows positions. With ``return_b64``, the arrays are
    base64 contiguous little-endian binary; the dtype marker fields let the
    widths change later without a wire break.
    """
    # 要 base64。
    if return_b64:
        # 先变成 numpy 数组。
        val_arr, idx_arr, null_prefix = build_flat_top_logprobs_arrays(
            top_logprobs_val, top_logprobs_idx, top_logprobs_num
        )
        # 再交给下一个函数编码。
        return _build_flat_top_logprobs_fields_from_arrays(
            side, val_arr, idx_arr, null_prefix, return_b64=True
        )
    # 开头有几行是空的，每行有几个。第一个 token 前面没有内容，所以没有概率。
    null_prefix, k = flat_top_logprobs_layout(top_logprobs_val, top_logprobs_num)
    # 组装字段。
    # Flatten the original python rows so the JSON numbers keep their full
    # (float64) precision.
    return {
        f"{side}_top_logprobs_val_flat": [
            v for row in top_logprobs_val[null_prefix:] for v in row
        ],
        f"{side}_top_logprobs_idx_flat": [
            i for row in top_logprobs_idx[null_prefix:] for i in row
        ],
        f"{side}_top_logprobs_shape": [len(top_logprobs_val) - null_prefix, k],
        f"{side}_top_logprobs_null_prefix": null_prefix,
    }


# 【干什么】同上，但输入已经是 numpy 数组。
def _build_flat_top_logprobs_fields_from_arrays(
    # "input" 或 "output"。
    side: str,
    # [形状] [行数, k]，概率值。
    val_arr: np.ndarray,
    # [形状] [行数, k]，token id。
    idx_arr: np.ndarray,
    # 开头有几行是空的。
    null_prefix: int,
    # 是否转成 base64 文本。
    return_b64: bool = False,
) -> Dict[str, Any]:
    """Build the flat response fields from [rows, k] arrays (see
    `_build_flat_top_logprobs_fields` for the field semantics)."""
    # 存放结果。
    fields: Dict[str, Any] = {}
    # 用 base64：直接编码原始字节，比写成十进制文字小得多。
    if return_b64:
        # 概率值：数组 → 字节 → base64 → 字符串。
        fields[f"{side}_top_logprobs_val_flat_b64"] = pybase64.b64encode(
            val_arr.tobytes()
        ).decode("utf-8")
        # token id，同样处理。
        fields[f"{side}_top_logprobs_idx_flat_b64"] = pybase64.b64encode(
            idx_arr.tobytes()
        ).decode("utf-8")
        # 告诉客户端每个数的类型，不然它不知道怎么还原。
        fields[f"{side}_top_logprobs_val_flat_b64_dtype"] = "float32"
        # token id 是 32 位整数。
        fields[f"{side}_top_logprobs_idx_flat_b64_dtype"] = "int32"
    # 不用 base64。
    else:
        # reshape(-1) 压成一维，再变成普通列表。
        fields[f"{side}_top_logprobs_val_flat"] = val_arr.reshape(-1).tolist()
        # token id 同样处理。
        fields[f"{side}_top_logprobs_idx_flat"] = idx_arr.reshape(-1).tolist()
    # 形状，客户端靠它把一维还原成二维。
    fields[f"{side}_top_logprobs_shape"] = [val_arr.shape[0], val_arr.shape[1]]
    # 开头空了几行。
    fields[f"{side}_top_logprobs_null_prefix"] = null_prefix
    # 返回组装好的字段。
    return fields


# [略过] 【干什么】把"每一步有哪些候选 token"压平成数组。
def _build_flat_sampling_mask_fields(
    # 各步的候选数据，以及是否转成 base64。
    chunks: List[SamplingMaskChunk], return_b64: bool
) -> Dict[str, Any]:
    """A finished request's sampling masks as flat arrays; base64 if ``return_b64``."""
    # 第一个字段：一共多少步。
    fields: Dict[str, Any] = {
        "output_token_sampling_mask_length": sum(len(c.lengths) for c in chunks)
    }
    # 三个数组依次处理：（输出字段名，来源属性，数据类型）。
    for name, attr, dtype in (
        ("output_token_sampling_mask_flat", "token_ids", np.int32),
        ("output_token_sampling_mask_row_lengths", "lengths", np.int32),
        ("output_token_sampling_logprobs_flat", "logprobs", np.float32),
    ):
        # 把各段接起来。前面放一个空数组，是为了没有数据时也不报错。
        values = np.concatenate(
            [np.empty(0, dtype)] + [getattr(c, attr) for c in chunks]
        )
        # 要 base64。
        if return_b64:
            # 数组 → 字节 → base64 → 字符串。
            fields[f"{name}_b64"] = pybase64.b64encode(values.tobytes()).decode("utf-8")
            # 附上数据类型。
            fields[f"{name}_b64_dtype"] = values.dtype.name
        # 不要 base64。
        else:
            # 变成普通列表。
            fields[name] = values.tolist()
    # 返回。
    return fields


# [略过] 【干什么】把这一步的候选 token 信息放进返回结果。
def _add_sampling_mask_to_meta_info(
    # 要写入的结果。
    meta_info: dict,
    # 这条请求的状态，历史数据累计在里面。
    state: ReqState,
    # 这次新到的数据，可能没有。
    chunk: Optional[SamplingMaskChunk],
    # 请求是否已经结束。
    finished: bool,
):
    # 有新数据。
    if chunk is not None:
        # 用户要压平格式。
        if state.obj.return_flat_raw_sampling_mask:
            # 先攒着，等结束时一次处理完。
            state.output_token_sampling_mask_chunks.append(chunk)
        # 普通格式。
        else:
            # 变成嵌套列表。
            masks, logprobs = chunk.to_lists(
                support_logprobs=state.obj.sampling_logprobs_mode == "support"
            )
            # 累计候选 token。
            state.output_token_sampling_mask.extend(masks)
            # 累计它们的概率。
            state.output_token_sampling_logprobs.extend(logprobs)
            # 写进结果。
            meta_info["output_token_sampling_mask"] = state.output_token_sampling_mask
            # 写进结果。
            meta_info["output_token_sampling_logprobs"] = (
                state.output_token_sampling_logprobs
            )
            # 一共多少步。
            meta_info["output_token_sampling_mask_length"] = len(
                state.output_token_sampling_mask
            )
    # 压平格式，并且请求结束了。
    # Built once on the finished response; streaming is rejected.
    if state.obj.return_flat_raw_sampling_mask and finished:
        # 一次性生成并写入。
        meta_info.update(
            _build_flat_sampling_mask_fields(
                state.output_token_sampling_mask_chunks,
                return_b64=state.obj.return_flat_raw_sampling_mask_b64,
            )
        )


# 【干什么】分词输入的三种形式。形式不同，传给分词器的写法也不同。
class InputFormat(Enum):
    """Input format types for tokenization handling."""

    # 一段文本。
    SINGLE_STRING = 1  # Regular single text like "Hello world"
    # 多段文本。
    BATCH_STRINGS = 2  # Regular batch like ["Hello", "World"]
    # （问题，文档）对，用于重排序模型。
    CROSS_ENCODER_PAIRS = 3  # Cross-encoder pairs like [["query", "document"]]


_NO_SCHEDULER_TIME_STATS = SchedulerOutputTimeStats()


# 【干什么】取出调度器记录的时间点，没有就用一个空对象代替，后面不用判断 None。
def _scheduler_time_stats(
    request_stats: RequestOutputStats,
) -> SchedulerOutputTimeStats:
    # or：左边是 None 时取右边。
    # Embedding requests, and requests whose own metrics are off, carry none.
    return request_stats.time_stats or _NO_SCHEDULER_TIME_STATS


_MANAGER_OWNED_FIELDS = ("model_path", "served_model_name")


# Grace period from ShutdownReq to SIGKILL for each scheduler.
_SCHEDULER_EXIT_TIMEOUT_SECS = 15


# 【一句话】见文件头。
# 【谁创建，活多久】主进程里一份（默认），与引擎同寿命。
# [坑] 英文说明写的是 "a process"，但默认情况下它不是独立进程，就在主进程里。
class TokenizerManager(TokenizerControlMixin, TokenizerManagerScoreMixin):
    """TokenizerManager is a process that tokenizes the text."""

    # 发给调度器的单条请求用哪个类。子类可以替换。
    tokenized_generate_req_type = TokenizedGenerateReqInput
    # 发给调度器的一批请求用哪个类。
    batch_tokenized_generate_req_type = BatchTokenizedGenerateReqInput
    # [略过] 调试用的检查，默认没有。
    canary_info_hook: Optional[CanaryInfoTokenizerManagerHook] = None

    # 停止 HTTP 服务的函数，由 HTTP 服务登记；直接使用 Engine 时没有。
    # Set by whoever owns the event loop, and left None for Engine and grpc,
    # which own no server. Class-level to leave the frozen __init__ alone.
    _server_stop_hook: Optional[Callable[[], None]] = None
    # 状态变化时要调用的函数，没人登记时是 None。
    _engine_state_changed_callback: Optional[Callable[[], None]] = None

    # 【干什么】登记"停止 HTTP 服务"的函数，退出时会调用。
    def set_server_stop_hook(self, hook: Callable[[], None]) -> None:
        # 存起来。
        self._server_stop_hook = hook

    # 【干什么】引擎状态变了，通知关心的人。
    def _notify_engine_state_changed(self) -> None:
        # 取出登记过的函数。
        callback = self._engine_state_changed_callback
        # 没人登记。
        if callback is None:
            # 不用通知。
            return
        try:
            # 调用它。
            callback()
        # 通知失败不能影响引擎自己，所以只记日志。
        except Exception:
            logger.exception("Engine-state change callback failed")

    # 【干什么】修改一个状态字段，只有真的变了才发通知。
    # 下面的 server_status、gracefully_exit、is_pause 都通过它来改。
    def _set_engine_state_field(self, name: str, value: Any) -> None:
        # 和原来一样。
        if value == getattr(self, name, None):
            # 不用做。
            return
        # 改成新值。
        setattr(self, name, value)
        # 通知。
        self._notify_engine_state_changed()

    # 【干什么】登记"状态变化时要调用的函数"。
    def set_engine_state_changed_callback(self, callback: Callable[[], None]) -> None:
        # 存起来。
        self._engine_state_changed_callback = callback

    # 【干什么】读取服务状态。@property 让方法用起来像普通字段。
    @property
    def server_status(self):
        # 返回实际存放的字段。
        return self._server_status

    # 【干什么】写 self.server_status = x 时，实际执行的是这个函数。
    @server_status.setter
    def server_status(self, value) -> None:
        # 修改并通知。
        self._set_engine_state_field("_server_status", value)

    # 【干什么】读取"是否正在退出"。
    @property
    def gracefully_exit(self) -> bool:
        # 返回实际存放的字段。
        return self._gracefully_exit

    # 【干什么】设置"是否正在退出"。收到退出信号时会设为 True。
    @gracefully_exit.setter
    def gracefully_exit(self, value: bool) -> None:
        # 修改并通知。
        self._set_engine_state_field("_gracefully_exit", value)

    # 【干什么】读取"是否暂停生成"。
    @property
    def is_pause(self) -> bool:
        # 返回实际存放的字段。
        return self._is_pause

    # 【干什么】设置"是否暂停生成"。
    @is_pause.setter
    def is_pause(self, value: bool) -> None:
        # 修改并通知。
        self._set_engine_state_field("_is_pause", value)

    # [略过] 【干什么】返回处理 OpenAI 聊天接口的类，子类可以换成自己的。
    @property
    def serving_chat_class(self):
        """Return the serving chat class for OpenAI API.

        Override in subclass to provide custom serving behavior.
        """
        from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat

        # 默认的实现。
        return OpenAIServingChat

    # 【干什么】建立主进程里的"前台"：接收请求、分词、发给调度器、等结果、返回。
    # [对照 nano-vllm] nano-vllm 在 LLMEngine 里直接调用 tokenizer，
    #      然后把 Sequence 交给调度器。这里单独成为一个类，因为中间隔着进程。
    # 怎么读：先看这张图，再把下面每个 init_* 对上号。
    # [图] 模型配置 → 分词器 → ZMQ 连接 → 请求登记表 → 日志
    #         → 权重更新 → LoRA → PD 分离 → 指标 → 消息分发表
    # 顺序有讲究：后面的步骤会用到前面建好的东西。
    def __init__(
        self,
        # 启动参数。
        server_args: ServerArgs,
        # 各进程的通信地址。
        port_args: PortArgs,
    ):
        # 保存启动参数。
        # Parse args
        self.server_args = server_args
        # 确认进程入口已经发布过配置，否则下面的 get_xxx() 会报错。
        assert_published(server_args, role="tokenizer")
        # 启动耗时，等调度器就绪后才知道。
        self.startup_time: Optional[Dict[str, Any]] = None
        # 并行配置。
        parallel = get_parallel()
        # 有几份 DP 副本。控制命令要等这么多个回复。
        self.elastic_worker_count = parallel.num_dp_ranks
        # [略过] 每份副本有几张卡。
        self.attn_replica_size = attn_replica_size()
        # [略过] 弹性扩容：正在扩到多大，没有在扩容时是 None。
        self.elastic_pending_ep_size = None
        # [略过] 弹性扩容：当前进行到哪一步。
        self.elastic_scale_phase = "idle"
        # [略过] 弹性扩容：上次的错误。
        self.elastic_last_error = None
        # 是否统计指标。
        self.enable_metrics = get_observability().enable_metrics
        # 流式返回时，每次只给新增的内容（True），还是给从头到现在的全部内容（False）。
        self.incremental_streaming_output = get_serving().incremental_streaming_output
        # 是否支持 LoRA。
        self.enable_lora = get_lora().enable_lora
        # 是否记录调用链追踪。
        self.enable_trace = get_observability().enable_trace
        # 输入太长时，是自动截断还是报错。
        self.allow_auto_truncate = get_serving().allow_auto_truncate
        # 是否跳过分词器。跳过后，用户只能直接传 token id。
        self.skip_tokenizer_init = get_serving().skip_tokenizer_init
        # 模型推荐的采样参数，用户没填时使用。
        self.preferred_sampling_params = get_serving().preferred_sampling_params
        # 崩溃时保存现场的目录。
        self.crash_dump_folder = get_observability().crash_dump_folder

        # 读模型配置：最大长度、词表大小等。
        # Init model config
        self.init_model_config()
        # [略过] 检查模型支不支持用显存共享传图片特征。
        self._validate_cuda_vmm_feature_transport_support()

        # 加载分词器。
        # Initialize tokenizer and multimodalprocessor
        self.init_tokenizer_and_processor()

        # 建立和调度器、detokenizer 的 ZMQ 连接。
        # Init inter-process communication
        self.init_ipc_channels(port_args)

        # 建立请求登记表 rid_to_state。这是本类最重要的数据。
        # Init running status
        self.init_running_status()

        # 准备请求日志。
        # Init logging and dumping
        self.init_request_logging_and_dumping()

        # 准备权重更新要用的锁。
        # Init weight update
        self.init_weight_update()

        # 准备 LoRA 登记表。
        # Init LoRA status
        self.init_lora()

        # [略过] 准备 PD 分离。
        # Init PD disaggregation and encoder disaggregation
        # Behind MultiTokenizerRouter, the router runs the PD bootstrap service.
        self.init_disaggregation(
            start_pd_bootstrap_service=self.tokenizer_ipc_name is None
        )

        # 启动指标收集和卡死检测。
        # Init metric collector and watchdog
        self.init_metric_collector_watchdog()
        # [略过] 调试用的检查。
        self.init_canary_info_hook()

        # 建立"消息类型 → 处理函数"的对应表。
        # Init request dispatcher
        self.init_request_dispatcher()

        # [略过] 准备传递向量的通道。
        # Init the CUDA IPC transport for GPU-resident embedding overrides
        self.init_positional_embeds_transport()

        # [略过] 准备传递图片特征的通道。它会开一个线程，所以放在最后，
        # 前面任何一步失败都不会留下没人管的线程。
        # Construct this last so later initialization failures cannot orphan
        # the transport's recycler thread.
        self.cuda_vmm_feature_transport = CudaVmmFeatureTransport(
            self.server_args, self.mm_processor
        )

        # 多个 tokenizer 进程时，向转发器报到。
        self.maybe_init_router_registration()

    # 【干什么】读取模型配置，把常用的值存成字段。
    def init_model_config(self):
        # 取出启动参数。
        server_args = self.server_args
        # 子类可以用 model_config_class 换成自己的配置类。
        model_config_class = getattr(self, "model_config_class", ModelConfig)

        # 模型路径。
        # Read model args
        self.model_path = get_model().model_path
        # 对外显示的模型名。
        self.served_model_name = get_serving().served_model_name
        # 读取并解析模型的 config.json。
        self.model_config = model_config_class.from_server_args(server_args)
        # 是生成模型还是向量模型。
        self.is_generation = self.model_config.is_generation
        # 模型能处理的最大长度（输入 + 输出）。
        self.context_len = self.model_config.context_len
        # 图片占位符的 token id。
        self.image_token_id = self.model_config.image_token_id
        # 输入长度上限。它取决于调度器分到多少显存，所以要等调度器就绪后再填。
        self.max_req_input_len = None  # Will be set later in engine.py
        # 是否按优先级调度。
        self.enable_priority_scheduling = get_schedule().enable_priority_scheduling
        # 请求没写优先级时用的默认值。
        self.default_priority_value = get_schedule().default_priority_value
        # [略过] 给特殊功能预留的 token 数，算长度时要加上。
        self.num_reserved_tokens = compute_num_reserved_tokens()
        # 是否检查"输入 + 要生成的长度"不超过上限。
        self.validate_total_tokens = True

    # 【干什么】加载分词器；多模态模型还要加载图片处理器。
    # 怎么读：先看 else 分支（纯文本模型），结束时只需要记住 self.tokenizer 有了值。
    def init_tokenizer_and_processor(self):
        # 取出启动参数。
        server_args = self.server_args

        # [略过] 多模态模型，并且没有要求只用语言部分。
        # Initialize tokenizer and processor
        if self.model_config.is_multimodal and not get_disagg().language_model_only:
            # 登记内置的图片处理器。
            import_processors("sglang.srt.multimodal.processors")
            # 登记需要特殊处理图片 token 的模型。
            register_token_space_models()
            # 用户提供了自己的处理器。
            if mm_process_pkg := envs.SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE.get():
                # 也登记，同名时覆盖内置的。
                import_processors(mm_process_pkg, overwrite=True)
            # 加载 HuggingFace 的 processor（它里面包含分词器）。
            _processor = get_processor_wrapper()
            # 决定图片特征用什么方式传给调度器。
            transport_mode = determine_tensor_transport_mode()

            # 创建处理器，它内部有线程池，可以同时处理多张图片。
            # We want to parallelize the image pre-processing so we create an executor for it
            # We create mm_processor for any skip_tokenizer_init to make sure we still encode
            # images even with skip_tokenizer_init=False.
            self.mm_processor = get_mm_processor(
                self.model_config.hf_config,
                server_args,
                _processor,
                transport_mode,
                model_config=self.model_config,
            )

            # 用户要求跳过分词器。
            if get_serving().skip_tokenizer_init:
                # 都设为 None。
                self.tokenizer = self.processor = None
            # 正常情况。
            else:
                # 保存 processor。
                self.processor = _processor
                # 从里面取出分词器。
                self.tokenizer = get_tokenizer_from_processor(self.processor)
                # 关掉分词器自己的多线程，避免和其他线程或进程冲突。
                os.environ["TOKENIZERS_PARALLELISM"] = "false"
        # 纯文本模型。
        else:
            # 不需要图片处理。
            self.mm_processor = self.processor = None

            # 用户要求跳过分词器。
            if get_serving().skip_tokenizer_init:
                # 没有分词器。
                self.tokenizer = None
            # 正常情况。
            else:
                # 从模型目录加载分词器。
                self.tokenizer = get_tokenizer(
                    get_serving().tokenizer_path,
                    tokenizer_mode=get_serving().tokenizer_mode,
                    trust_remote_code=get_model().trust_remote_code,
                    revision=get_model().revision,
                    tokenizer_backend=get_serving().tokenizer_backend,
                )

        # 开启了"动态合并分词"：把短时间内到达的多个请求合在一起分词，更快。
        # Initialize async dynamic batch tokenizer if enabled (common for both multimodal and non-multimodal)
        if (
            get_serving().enable_dynamic_batch_tokenizer
            and not get_serving().skip_tokenizer_init
        ):
            # 创建它。
            self.async_dynamic_batch_tokenizer = AsyncDynamicbatchTokenizer(
                self.tokenizer,
                # 一次最多合并多少个。
                max_batch_size=get_serving().dynamic_batch_tokenizer_batch_size,
                # 最多等多久来凑一批。
                batch_wait_timeout_s=get_serving().dynamic_batch_tokenizer_batch_timeout,
            )
        # 没开启。
        else:
            # 设为 None，分词时会检查。
            self.async_dynamic_batch_tokenizer = None

    # [略过] 【干什么】检查模型是否支持用显存共享的方式传图片特征。
    def _validate_cuda_vmm_feature_transport_support(self) -> None:
        # 没用这种方式。
        if get_mm().mm_feature_transport != "cuda_vmm":
            # 不用检查。
            return

        from sglang.srt.model_loader.utils import get_model_architecture

        # 找到模型对应的类。
        model_class, _ = get_model_architecture(self.model_config)
        # 模型类没有声明支持。
        if not getattr(model_class, "supports_cuda_vmm_feature_transport", False):
            # 启动时就报错，不要等到处理请求才失败。
            raise ValueError(
                "--mm-feature-transport=cuda_vmm is not supported by model class "
                f"{model_class.__name__}"
            )

    # 【干什么】建立两条 ZMQ 线：发给调度器、从反分词进程收。
    # 用的是 zmq.asyncio：等消息时只挂起当前协程，不会卡住整个主进程。
    def init_ipc_channels(self, port_args: PortArgs):
        # 异步版的 ZMQ 上下文，参数 2 是后台 IO 线程数。
        context = zmq.asyncio.Context(2)
        # 收结果的连接。True 表示由这一端绑定地址，别人来连。
        self.recv_from_detokenizer = get_zmq_socket(
            # PULL = 只收不发。
            context, zmq.PULL, port_args.tokenizer_ipc_name, True
        )
        # 默认只有一个分词进程。
        if get_serving().tokenizer_worker_num == 1:
            # 绑定发请求的地址，调度器会主动来连。
            self.send_to_scheduler = get_zmq_socket(
                # PUSH = 只发不收。
                context, zmq.PUSH, port_args.scheduler_input_ipc_name, True
            )
            # 只有一个分词进程，不需要说明"结果送回哪里"。
            self.tokenizer_ipc_name = None
        else:
            # [略过] 多个分词进程：先发给路由器，由它转给调度器。
            # Use tokenizer_worker_ipc_name in multi-tokenizer mode
            self.send_to_scheduler = get_zmq_socket(
                # 路由器已经绑定了地址，这里是连接，所以是 False。
                context, zmq.PUSH, port_args.tokenizer_worker_ipc_name, False
            )
            # 自己的收件地址，要附在每个请求上。
            self.tokenizer_ipc_name = port_args.tokenizer_ipc_name

        # 读取各调度器公布的忙碌程度。
        self.load_snapshot_reader = create_load_snapshot_reader(
            # 通信地址。
            port_args,
            # 说明是谁在读，不同的读者建立连接的方式不同。
            caller="TokenizerManager",
        )

    # 【干什么】把消息塞进通往调度器的 socket，立刻返回，不等调度器处理。
    # [略过] tokenizer_ipc_name 只在多个分词进程时有值，用来标明"结果送回哪个进程"。
    def _dispatch_to_scheduler(self, obj: Any) -> None:
        # [略过] 多个分词进程时，
        if self.tokenizer_ipc_name is not None:
            # 在请求上写明收件地址。
            stamp_http_worker_ipc(obj, self.tokenizer_ipc_name)
        # 序列化并发送。消息先进入 ZMQ 的发送缓冲，由后台线程送出。
        sock_send(self.send_to_scheduler, obj)

    # 【干什么】把一条消息异步地发给调度器。
    # 和 _dispatch_to_scheduler 的区别：发送队列满时会让出执行权，不会卡住其他请求。
    async def _async_dispatch_to_scheduler(self, obj: Any) -> None:
        # 有多个 tokenizer 进程。
        if self.tokenizer_ipc_name is not None:
            # 在消息上写明"结果请送回我这里"。
            stamp_http_worker_ipc(obj, self.tokenizer_ipc_name)
        # 发送。
        await async_sock_send(self.send_to_scheduler, obj)

    # 【干什么】建立运行时要用的各种状态。
    def init_running_status(self):
        # [状态] 最重要的表：请求编号 → 这条请求的状态。
        # 发请求时登记，结果回来时靠编号找到它，结束后删除。
        # Request states
        self.rid_to_state: Dict[str, ReqState] = {}
        # [略过] 编码器是否已经接手某条请求。
        self.encoder_dispatch_ready: Dict[str, threading.Event] = {}
        # 事件循环，收到第一个请求时才设置。
        self.event_loop = None
        # 保存后台任务。[坑] asyncio 只弱引用任务，不存起来可能中途被回收。
        self.asyncio_tasks = set()
        # 同样是为了防止任务被回收。
        # Keep pending LoRA release tasks alive.
        self._lora_release_tasks = set()

        # 启动中。服务准备好之后才会变成 Up。
        # Health check
        self.server_status = ServerStatus.Starting
        # 还没有要退出。
        self.gracefully_exit = False
        # 上次收到结果的时间。健康检查用它判断引擎是否还在工作。
        self.last_receive_tstamp = real_time()

        # 会话编号 → 等待"会话已打开"回复的对象。
        # Session
        self.session_futures = {}  # session_id -> asyncio event

        # 监视子进程的线程，之后由 Engine 设置。
        # Subprocess liveness watchdog — set by Engine or http_server after construction
        self._subprocess_watchdog = None

    # 【干什么】服务是否健康：启动完成，没有故障，也不在退出过程中。
    def is_healthy(self) -> bool:
        """Return whether startup completed and the server is neither unhealthy nor shutting down."""
        # 两个条件都满足才算健康。
        return not self.gracefully_exit and self.server_status == ServerStatus.Up

    # 【干什么】是否可以接收新请求。比 is_healthy 多一个条件：没有暂停。
    def is_ready(self) -> bool:
        """Return whether this server should receive new requests."""
        # 暂停期间引擎是健康的，但不该再给它发请求。
        return not self.is_pause and self.is_healthy()

    # 【干什么】准备请求日志和数据保存功能。
    def init_request_logging_and_dumping(self):
        # 请求日志记录器。
        # TODO: Refactor and organize the log export code.
        # Request logging
        self.request_logger = RequestLogger(
            # 是否记录请求。
            log_requests=get_observability().log_requests,
            # 记录得多详细，级别越高内容越多。
            log_requests_level=get_observability().log_requests_level,
            # 日志的格式。
            log_requests_format=get_observability().log_requests_format,
            # 写到哪里：屏幕或文件。
            log_requests_target=get_observability().log_requests_target,
        )

        # 保存请求数据的目录，空表示不保存。
        # Dumping
        self.dump_requests_folder = ""  # By default do not dump
        # 攒够多少条才写一次文件。
        self.dump_requests_threshold = 1000
        # 不保存的字段，它们体积太大。
        self.dump_requests_exclude_meta_keys: List[str] = [
            # MoE 专家选择记录。
            "routed_experts",
            # 隐藏状态。
            "hidden_states",
        ]
        # 等待写入文件的请求。
        self.dump_request_list: List[Tuple] = []
        # 最近 5 分钟已完成的请求，崩溃时一起保存，方便重现问题。
        # (finish time, pickled (obj, out_dict, created time, finish time))
        self.crash_dump_request_list: deque[Tuple[float, bytes]] = deque()
        # 是否已经保存过现场，避免重复。
        self.crash_dump_performed = False  # Flag to ensure dump is only called once

        # 记日志时要跳过哪些字段。
        # Initialize performance metrics loggers with proper skip names
        _, obj_skip_names, out_skip_names = self.request_logger.metadata
        # 按请求导出指标的管理器。
        self.request_metrics_exporter_manager = RequestMetricsExporterManager(
            self.server_args, obj_skip_names, out_skip_names
        )

    # 【干什么】准备权重更新要用的锁和变量。
    def init_weight_update(self):
        # 权重是否已经就位。
        # Initial weights status
        self.initial_weights_loaded = True
        # [略过] 配置要求：先等外部送来权重，再对外服务。
        if get_model().checkpoint_engine_wait_weights_before_ready:
            # 所以现在还没就位。
            self.initial_weights_loaded = False

        # 读写锁。每个请求拿"读锁"，可以同时有很多个；
        # 更新权重拿"写锁"，必须等所有请求结束。
        # 这样不会出现"一条回答的前半段用旧权重、后半段用新权重"。
        # Weight updates
        # The event to notify the weight sync is finished.
        self.model_update_lock = RWLock()
        # 等待调度器回复"更新完成"的对象。
        self.model_update_result: Optional[Awaitable[UpdateWeightFromDiskReqOutput]] = (
            None
        )
        # 要等几个调度器回复。
        self.model_update_expected_workers = self.elastic_worker_count
        # 已经收到的回复。
        self.model_update_tmp: List[UpdateWeightFromDiskReqOutput] = []
        # 是否暂停生成。
        self.is_pause = False
        # 条件变量：暂停时，新请求在这里睡眠，继续时一起唤醒。
        self.is_pause_cond = asyncio.Condition()
        # 多个 tokenizer 进程时，等待"所有进程都已暂停"的确认。
        # Future for awaiting pause/continue broadcast confirmation
        self._pause_continue_future: Optional[asyncio.Future] = None

    # 【干什么】准备 LoRA 相关的登记表和锁。
    def init_lora(self):
        # 当前可用的 LoRA。启动参数里写的会先登记好。
        # LoRA
        # Initialize the `LoRARegistry` with initial LoRA adapter paths provided in `server_args`.
        # The registry dynamically updates as adapters are loaded / unloaded during runtime. It
        # serves as the source of truth for available adapters and maps user-friendly LoRA names
        # to internally used unique LoRA IDs.
        self.lora_registry = LoRARegistry(get_lora().lora_paths)
        # 加载、卸载要排队做，但不影响正在进行的推理。
        # Lock to serialize LoRA update operations.
        # Please note that, unlike `model_update_lock`, this does not block inference, allowing
        # LoRA updates and inference to overlap.
        self.lora_update_lock = asyncio.Lock()
        # 曾经加载过的所有 LoRA。显存不够被换出后，可以靠它重新加载。
        # A cache for mapping the lora_name for LoRA adapters that have been loaded at any
        # point to their latest LoRARef objects, so that they can be
        # dynamically loaded if needed for inference
        self.lora_ref_cache: Dict[str, LoRARef] = {}
        # 卸载到一半的 LoRA。
        # Preserve the adapter ID across incomplete cleanup retries.
        self.pending_lora_unloads: Dict[str, str] = {}
        # 启动参数里写了 LoRA。
        if get_lora().lora_paths is not None:
            # 逐个处理。
            for lora_ref in get_lora().lora_paths:
                # 记到缓存里。
                self.lora_ref_cache[lora_ref.lora_name] = lora_ref

    # [略过] 【干什么】准备 PD 分离（prefill 和 decode 在不同机器）和编码器分离。
    def init_disaggregation(self, *, start_pd_bootstrap_service: bool = True):
        # 当前角色：null（不分离）、prefill 或 decode。
        # PD Disaggregation
        self.disaggregation_mode = DisaggregationMode(get_disagg().disaggregation_mode)
        # 引导服务：decode 端靠它找到 prefill 端。必须存成字段，否则会被回收。
        # Keep a reference so the bootstrap server is not garbage-collected.
        self.bootstrap_server = (
            # 需要时才启动。
            start_disagg_service() if start_pd_bootstrap_service else None
        )
        # 测试用的编号计数器。
        # Single-source counter for auto-assigning fake bootstrap_room.
        self.fake_bootstrap_room_counter = 0

        # 编码器的引导服务。
        # Encoder Disaggregation
        self.encoder_bootstrap_server = None
        # 本实例只跑语言部分，图片由别的机器编码。
        if get_disagg().language_only:
            from sglang.srt.disaggregation.encoder.receiver import (
                EncoderBootstrapServer,
            )

            # 编码器的地址列表。
            # Shared mutable URL list: the bootstrap server appends / removes
            # entries as encoders register, the receiver reads from the same
            # list.  Pre-populated with static --encoder-urls so the legacy
            # CLI flag still works (alongside dynamic registrations).
            self.encoder_urls: List[str] = list(get_disagg().encoder_urls)
            # 启动服务，新的编码器可以随时来登记。
            self.encoder_bootstrap_server = EncoderBootstrapServer(
                # 监听地址。
                host=get_serving().host,
                # 监听端口。
                port=get_disagg().encoder_bootstrap_port,
                # 和上面是同一个列表对象，登记后这里立刻可见。
                urls=self.encoder_urls,
            )
            # 负责向编码器要图片特征的对象。
            self.mm_receiver = create_mm_receiver(
                self.server_args,
                dtype=self.model_config.dtype,
                hf_config=self.model_config.hf_config,
                encode_urls=self.encoder_urls,
            )

    # 【干什么】准备指标收集和卡死检测。
    def init_metric_collector_watchdog(self):
        # 开了指标统计。
        # Metrics
        if self.enable_metrics:
            # 每个指标附带的标签，例如模型名。
            labels = tokenizer_metric_labels()
            # 找到要用的收集类，插件可以替换。
            tokenizer_collector_cls = resolve_collector_class(
                STAT_LOGGER_ROLE_TOKENIZER,
                TokenizerMetricsCollector,
            )
            # 创建收集器。
            self.metrics_collector = tokenizer_collector_cls(
                server_args=self.server_args,
                labels=labels,
                # 首个 token 延迟（TTFT）的统计区间。
                bucket_time_to_first_token=get_observability().bucket_time_to_first_token,
                # 请求总耗时的统计区间。
                bucket_e2e_request_latency=get_observability().bucket_e2e_request_latency,
                # 相邻 token 间隔（ITL）的统计区间。
                bucket_inter_token_latency=get_observability().bucket_inter_token_latency,
            )

            # 另开一个线程，统计本进程的 CPU 占用。
            start_cpu_monitor_thread("tokenizer")

        # 记录垃圾回收的停顿。
        configure_gc_logging("Tokenizer Manager")
        # 卡死检测：主循环太久没有动静就打印各线程的位置。
        self.soft_watchdog = Watchdog.create(
            debug_name="TokenizerManager",
            # 超过多少秒算卡住。
            watchdog_timeout=get_device().soft_watchdog_timeout,
            # soft：只打印信息，不结束进程。
            soft=True,
            # 测试用：故意卡住多少秒。
            test_stuck_time=envs.SGLANG_TEST_STUCK_TOKENIZER.get(),
        )

    # [略过] 【干什么】创建调试用的检查，没开启时是 None。
    def init_canary_info_hook(self):
        # 按配置决定是否创建。
        self.canary_info_hook = CanaryInfoTokenizerManagerHook.maybe_create()

    # 【干什么】保存启动耗时，并记入指标。
    def set_startup_time(self, startup_time: Dict[str, Any]) -> None:
        # 保存。
        self.startup_time = startup_time
        # 开了指标统计。
        if self.enable_metrics:
            # 记入指标。
            self.metrics_collector.emit_startup_time(startup_time)

    # [略过] 【干什么】准备传递替换向量的通道。
    def init_positional_embeds_transport(self):
        # 创建通道，用第一张卡中转。
        self.positional_embeds_transport = PositionalEmbedsTransport(
            self.server_args.base_gpu_id, self.mm_processor
        )

    # 【干什么】多个 tokenizer 进程时，向转发器报到，之后才能收到"暂停/继续"通知。
    def maybe_init_router_registration(self):
        # 只有一个进程。
        if self.tokenizer_ipc_name is None:
            # 不用报到。
            return
        # 带上自己的接收地址。
        # Register this worker with the router for pause/continue broadcasting
        reg = TokenizerWorkerRegistrationReq(worker_ipc_name=self.tokenizer_ipc_name)
        # 发出去。
        self._dispatch_to_scheduler(reg)

    # 【干什么】建立"收到什么类型的消息 → 调用哪个函数"的对应表。
    # 【何时被用到】handle_loop 收到不是生成结果的消息时。
    # 生成结果（BatchStrOutput 等）在 handle_loop 里单独处理，不走这张表。
    def init_request_dispatcher(self):
        # 每一项是（消息类型，处理函数）。
        self._result_dispatcher = TypeBasedDispatcher(
            [
                (AbortReq, self._handle_abort_req),
                (OpenSessionReqOutput, self._handle_open_session_req_output),
                (
                    UpdateWeightFromDiskReqOutput,
                    self._handle_update_weights_from_disk_req_output,
                ),
                (FreezeGCReq, lambda x: None),
                # For handling case when scheduler skips detokenizer and forwards back to the tokenizer manager, we ignore it.
                (HealthCheckOutput, lambda x: None),
                # Same skip-detokenizer forwarding case as above.
                (ConfigureLoggingReq, lambda x: None),
                (ActiveRanksOutput, self.update_active_ranks),
                (ElasticScaleUpdateReq, self.forward_elastic_scale_update),
                (PauseContinueBroadcastReq, self._handle_pause_continue_broadcast),
            ]
        )
        # 再加上其他控制命令，它们都是"发出去，等回复"的形式。
        self.init_communicators()

        # 采样参数的类，子类可以替换。
        self.sampling_params_class = SamplingParams
        # 信号处理的类，子类可以替换。
        self.signal_handler_class = SignalHandler

    # 【干什么】处理一个请求的全过程：登记 → 分词 → 发送 → 等结果 → 逐段返回。
    # 【何时被调用】每来一个 HTTP 请求（或 Engine.generate），就有一个协程在跑它。
    # 【输入 / 输出】异步生成器。流式请求 yield 很多次，非流式只 yield 一次。
    # 【副作用】往 rid_to_state 里登记；向调度器发消息。
    #
    # [图]
    #   normalize --> _init_req_state --> pause gate --> _tokenize_one_request
    #                  (register rid)                            |
    #                                                            v
    #   yield <-- _stream_one_response <-- wait event <-- _send_one_request
    #               ^                         ^
    #               |____ loop if stream _____|
    #
    # [对照 nano-vllm] 相当于 add_request() 加上 while not is_finished(): step()。
    #   区别：这里不驱动调度器，发出去之后只是等。
    async def generate_request(
        self,
        # 用户的请求，可能是一条，也可能是一批。
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        # HTTP 请求对象，用来检查用户是否断开。直接用 Engine 时是 None。
        request: Optional[fastapi.Request] = None,
    ):
        # 第 1 段：确保"收结果"的后台协程已经启动。第一个请求到来时才创建，之后直接返回。
        self.auto_create_handle_loop()

        # 补全参数：没有 rid 的生成一个，判断是单条还是一批，等等。
        # Normalize the request
        obj.normalize_batch_and_arguments()
        # 没指定优先级就填默认值，并检查数值范围。
        self._set_default_priority(obj)
        # 检查"思考长度上限"能不能用，三个条件同时成立就报错：
        if (
            # 是生成请求，
            isinstance(obj, GenerateReqInput)
            # 用户设了思考长度上限，
            and obj.max_thinking_tokens is not None
            # 但服务没有开启严格思考模式，没法真正限制住。
            and not get_serving().enable_strict_thinking
        ):
            # 告诉用户启动时要加什么参数。
            raise ValueError(
                "max_thinking_tokens requires the server to be launched with "
                "--enable-strict-thinking"
            )

        # [略过] 用户指定要发到哪个 DP 副本时，检查编号是否合法。
        if isinstance(obj, GenerateReqInput) and obj.routed_dp_rank is not None:
            # 当前有几份 DP 副本。
            num_dp_ranks = self.elastic_worker_count
            # 只有一份，指定 0 号等于没指定，忽略即可。
            if num_dp_ranks <= 1 and obj.routed_dp_rank == 0:
                logger.debug(
                    f"routed_dp_rank={obj.routed_dp_rank} is ignored because num_dp_ranks={num_dp_ranks}"
                )
            # 编号超出范围，
            elif obj.routed_dp_rank < 0 or obj.routed_dp_rank >= num_dp_ranks:
                # 就报错。
                raise ValueError(
                    f"routed_dp_rank={obj.routed_dp_rank} out of range [0, {num_dp_ranks})"
                )

        # 第 2 段：登记。
        # [状态] rid_to_state 里多了这个 rid。必须先登记再发送，
        #        否则结果回来时找不到主人，会被丢掉。
        self._init_req_state(obj, request)
        # 把本次请求对应的 ReqState 单独存一份，出错清理时要用。
        request_states = {
            # 编号 → 状态。
            rid: self.rid_to_state[rid]
            # 单条请求只有一个编号，统一包装成列表来处理。
            for rid in ([obj.rid] if obj.is_single else obj.rid)
        }
        # 逐个标记，
        for state in request_states.values():
            # 表示"正停在暂停门口"。全部取消时，停在门口的请求不会被取消。
            state.waiting_at_pause_gate = True
        try:
            # [略过] 多模态编码器单独部署时用。
            if get_disagg().language_only:
                # 把图像发给编码器去处理。
                self._handle_epd_disaggregation_encode_request(obj)

            # 按设置把请求内容写进日志，默认不写。
            # Log the request
            self.request_logger.log_received_request(obj, self.tokenizer, request)

            # 第 3 段：引擎被暂停（例如正在换权重）时，新请求停在这里等。
            # 拿到条件变量的锁。
            async with self.is_pause_cond:
                # 没暂停就立刻通过；暂停了就等在这里，恢复时会被叫醒。
                await self.is_pause_cond.wait_for(lambda: not self.is_pause)
                # 已经通过，
                for state in request_states.values():
                    # 取消"停在门口"的标记。
                    state.waiting_at_pause_gate = False

            # [并发] 读写锁：请求拿"读锁"，可以同时有很多个；换权重拿"写锁"，必须等
            #        已有的请求都做完。这样一个请求不会前半段用旧权重、后半段用新权重。
            #        例外：引擎已被暂停时，update_weights_from_disk 不拿写锁，直接换。
            # 从这里到请求结束，一直拿着读锁。
            async with self.model_update_lock.reader_lock:
                # 用了 LoRA 就检查并加载；没用则直接返回。
                await self._validate_and_resolve_lora(obj)

                # 第 4 段：分词 → 发送 → 等结果。
                # 只有一条请求，是最常见的情况。
                # Tokenize the request and send it to the scheduler
                if obj.is_single:
                    # 把文本变成 token id，得到要发给调度器的对象。
                    tokenized_obj = await self._tokenize_one_request(obj)
                    # 取出刚才登记的状态。
                    state = self.rid_to_state[obj.rid]
                    # 用户要求返回 prompt 的 token id，
                    if obj.return_prompt_token_ids:
                        # 就存一份，返回结果时带上。
                        state.prompt_token_ids = list(tokenized_obj.input_ids)
                    # 发给调度器。发出后立刻返回，不等结果。
                    await self._send_one_request(tokenized_obj)
                    # 等结果，来一段处理一段。
                    async for response in self._wait_one_response(obj, request):
                        # 交给上层。流式请求会执行多次。
                        yield response
                else:
                    # 一批请求：对每条做同样的事，再把结果合起来。
                    # 分别分词、发送、等待。
                    async for response in self._handle_batch_request(
                        # 带上全部状态。
                        obj, request, request_states
                    ):
                        # 交给上层。
                        yield response
        # 第 5 段：出错时清理登记信息，否则 rid_to_state 会越积越多。
        # 还没发出去的直接删；已经发出去的要通知调度器取消，不然它会白算。
        except BaseException:
            # 逐个清理本次登记的状态。
            # _init_req_state created a rid_to_state entry per (sub-)request up
            # front. The normal remover is the scheduler-response path
            # (_handle_batch_output), so a failure *before* a request reaches the
            # scheduler -- e.g. input-length validation rejecting an over-context
            # request -- would otherwise leak those entries forever. Drop
            # undelivered states, but abort dispatched requests for scheduler-side
            # cleanup.
            self._release_req_states_on_failure(request_states)
            # 把原来的异常继续抛出，让用户看到错误原因。
            raise

    # 【干什么】判断输入是哪种形式。
    def _detect_input_format(
        # 文本，以及是不是重排序请求。
        self, texts: Union[str, List[str]], is_cross_encoder: bool
    ) -> InputFormat:
        # 就是一个字符串。
        if isinstance(texts, str):
            # 单条文本。
            return InputFormat.SINGLE_STRING

        # 重排序请求，并且第一项是长度为 2 的列表。
        if (
            is_cross_encoder
            and len(texts) > 0
            and isinstance(texts[0], list)
            and len(texts[0]) == 2
        ):
            # （问题，文档）对。
            return InputFormat.CROSS_ENCODER_PAIRS

        # 其余都当作多条文本。
        return InputFormat.BATCH_STRINGS

    # 【干什么】统一成列表，这样后面只需要处理一种情况。
    def _prepare_tokenizer_input(
        # 原始文本和它的形式。
        self, texts: Union[str, List[str]], input_format: InputFormat
    ) -> Union[List[str], List[List[str]]]:
        """Prepare input for the tokenizer based on detected format."""
        # 单条文本。
        if input_format == InputFormat.SINGLE_STRING:
            # 外面包一层列表。
            return [texts]  # Wrap single string for batch processing
        # （问题，文档）对。
        elif input_format == InputFormat.CROSS_ENCODER_PAIRS:
            # 本来就是列表，不用改。
            return texts  # Already in correct format: [["query", "doc"]]
        # 多条文本。
        else:  # BATCH_STRINGS
            # 不用改。
            return texts  # Already in correct format: ["text1", "text2"]

    # 【干什么】和上一个函数相反：单条输入时，把外面那层列表去掉。
    def _extract_tokenizer_results(
        self,
        # 分词结果，每条文本一个列表。
        input_ids: List[List[int]],
        # 句子编号，只有重排序模型才有。
        token_type_ids: Optional[List[List[int]]],
        # 输入的形式。
        input_format: InputFormat,
        # 原来有几条。
        original_batch_size: int,
    ) -> Union[
        Tuple[List[int], Optional[List[int]]],
        Tuple[List[List[int]], Optional[List[List[int]]]],
    ]:
        """Extract results from tokenizer output based on input format."""

        # 单条文本，或只有一对（问题，文档）。
        # For single inputs (string or single cross-encoder pair), extract first element
        if (
            input_format in [InputFormat.SINGLE_STRING, InputFormat.CROSS_ENCODER_PAIRS]
            and original_batch_size == 1
        ):
            # 取出唯一的一项，没有就是空列表。
            single_input_ids = input_ids[0] if input_ids else []
            # 句子编号同样处理。
            single_token_type_ids = token_type_ids[0] if token_type_ids else None
            # 返回去掉外层后的结果。
            return single_input_ids, single_token_type_ids

        # 真的是多条，保持列表的列表。
        # For true batches, return as-is
        return input_ids, token_type_ids

    # 【干什么】分词：文本 → token id。单条和多条都走这里。
    # [例] "你好" → [108386]；["你好", "嗨"] → [[108386], [...]]（数字只是示意）
    # 流程：判断形式 → 包成列表 → 分词 → 去掉多余的外层
    async def _tokenize_texts(
        # 文本，以及是不是重排序请求。
        self, texts: Union[str, List[str]], is_cross_encoder: bool = False
    ) -> Union[
        Tuple[List[int], Optional[List[int]]],
        Tuple[List[List[int]], Optional[List[List[int]]]],
    ]:
        # 没有文本，或者没有分词器。
        if (
            texts is None
            or (isinstance(texts, list) and len(texts) == 0)
            or self.tokenizer is None
        ):
            # 报错。
            raise ValueError("texts cannot be empty and tokenizer must be initialized")

        # 判断形式。
        # Step 1: Detect input format and prepare for tokenization
        input_format = self._detect_input_format(texts, is_cross_encoder)
        # 包成列表。
        tokenizer_input = self._prepare_tokenizer_input(texts, input_format)
        # 一共几条。
        original_batch_size = len(texts) if not isinstance(texts, str) else 1

        # 重排序模型需要额外返回句子编号，用来区分问题和文档。
        # Step 2: Set up tokenizer arguments
        tokenizer_kwargs = (
            {"return_token_type_ids": is_cross_encoder} if is_cross_encoder else {}
        )

        # 动态合并只用于单条文本；本来就是一批的不需要再合并。
        # Step 3: Choose tokenization strategy
        use_async_tokenizer = (
            self.async_dynamic_batch_tokenizer is not None
            and input_format == InputFormat.SINGLE_STRING
        )

        # 用动态合并。
        if use_async_tokenizer:
            logger.debug("Using async dynamic batch tokenizer for single text")
            # 等它凑够一批并分好词。等待期间可以处理其他请求。
            result = await self.async_dynamic_batch_tokenizer.encode(
                tokenizer_input[0], **tokenizer_kwargs
            )
            # 包一层，和另一条分支的格式保持一致。
            # Convert to batch format for consistency
            input_ids = [result["input_ids"]]
            # 句子编号同样包一层，没有就是 None。
            token_type_ids = (
                [result["token_type_ids"]]
                if is_cross_encoder and result.get("token_type_ids")
                else None
            )
        # 直接用分词器。
        else:
            logger.debug(f"Using regular tokenizer for {len(tokenizer_input)} inputs")

            # 慢速分词器（纯 Python 实现）。
            if not is_cross_encoder and (not getattr(self.tokenizer, "is_fast", False)):
                # 一条一条地分词。
                input_ids = [self.tokenizer.encode(t) for t in tokenizer_input]
                # 没有句子编号。
                token_type_ids = None
            # 快速分词器（Rust 实现）。
            else:
                # 一次处理全部文本。
                encoded = self.tokenizer(tokenizer_input, **tokenizer_kwargs)
                # 取出 token id。
                input_ids = encoded["input_ids"]
                # 需要时取出句子编号。
                token_type_ids = (
                    encoded.get("token_type_ids") if is_cross_encoder else None
                )

        # [略过] 某个向量模型的特殊处理：结尾要补一个结束符。
        # vLLM's OpenAI embeddings endpoint includes special tokens for
        # encoder models. EmbeddingGemma's restored Gemma tokenizer adds BOS
        # but, by its checkpoint default, omits EOS. Add EOS explicitly here
        # rather than mutating tokenizer-global post-processing state.
        if (
            self.model_config.is_embedding_gemma
            and self.tokenizer.eos_token_id is not None
        ):
            # 逐条检查，结尾没有才补。
            input_ids = [
                (
                    ids
                    if ids and ids[-1] == self.tokenizer.eos_token_id
                    else [*ids, self.tokenizer.eos_token_id]
                )
                for ids in input_ids
            ]

        # 去掉多余的外层后返回。
        # Step 4: Extract results based on input format
        return self._extract_tokenizer_results(
            input_ids, token_type_ids, input_format, original_batch_size
        )

    # 【干什么】把一条请求变成 TokenizedGenerateReqInput。
    # 怎么读：纯文本请求只需看：input_ids 有就直接用，没有就调用 _tokenize_texts，
    #        最后交给 _create_tokenized_object 组装。中间大段都是多模态处理。
    async def _tokenize_one_request(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
    ):
        """Tokenize one request."""
        # 默认没有直接给向量。
        # Tokenize
        input_embeds = None
        # 用户给的文本，可能是 None。
        input_text = obj.text
        # [略过] 分段编号，BERT 类模型才用。
        token_type_ids = None
        # 有没有带图像、视频或音频。
        contains_mm_input = obj.contains_mm_input()
        # [略过] 是否为句子对打分的请求。
        is_cross_encoder_request = (
            # 只有向量类请求才可能是。
            isinstance(obj, EmbeddingReqInput) and obj.is_cross_encoder_request
        )
        # 三种输入，优先级从高到低：直接给向量、直接给 token id、给文本。
        # [略过] 直接给向量时必须关掉前缀缓存：缓存按 token id 匹配，向量没有 id 可比。
        if obj.input_embeds is not None:
            # 没有关掉前缀缓存，
            if not get_memory().disable_radix_cache:
                # 就报错，并告诉用户加什么参数。
                raise ValueError(
                    "input_embeds is provided while disable_radix_cache is False. "
                    "Please add `--disable-radix-cache` when you launch the server "
                    "if you want to use input_embeds as inputs."
                )
            # 取出向量。
            input_embeds = obj.input_embeds
            # 可能同时给了 token id，也取出来。
            input_ids = obj.input_ids
        # 第二种：直接给了 token id，跳过分词，速度最快。
        elif obj.input_ids is not None:
            # 原样使用。
            input_ids = obj.input_ids
        else:
            # 第三种：给的是文本，但启动时跳过了分词器，没法处理。
            if self.tokenizer is None:
                # 提示用户改传 token id。
                raise ValueError(
                    "The engine initialized with skip_tokenizer_init=True cannot "
                    "accept text prompts. Please provide input_ids or re-initialize "
                    "the engine with skip_tokenizer_init=False."
                )

            # [略过] 有些多模态模型会自己处理原始文本，这里就不用先分词：
            # Avoid tokenizing a raw multimodal prompt when the processor will
            # expand its placeholders and replace input_ids below.
            if (
                # 有多模态处理器，
                self.mm_processor
                # 请求里带了图像等内容，
                and contains_mm_input
                # 并且这个处理器声明了"我自己生成 token id"。
                and getattr(
                    self.mm_processor,
                    "generates_input_ids_from_raw_prompt",
                    False,
                )
            ):
                # 先留空，后面由处理器填上。
                input_ids = None
            # [略过] 只有音频没有文本，例如语音识别。
            # For audio-only requests (e.g., Whisper), text may be empty.
            # The multimodal processor will provide input_ids later.
            elif not input_text and self.mm_processor and contains_mm_input:
                # 先放空列表，后面由处理器填上。
                # Use empty placeholder - multimodal processor will override
                input_ids = []
            else:
                # 普通文本走这里：真正调用分词器。
                # [例] "Hello world" → 类似 [9906, 1917]，具体数字取决于模型。
                input_ids, token_type_ids = await self._tokenize_texts(
                    # 第二个参数对普通文本是 False。
                    input_text, is_cross_encoder_request
                )

        # 带了图像，但启动时声明了只加载语言部分，
        if contains_mm_input and get_disagg().language_model_only:
            # 就报错。
            raise ValueError(
                "Multimodal inputs are not supported when --language-model-only "
                "is set; the encoder is not loaded. Restart without the flag."
            )

        # 模型的 HuggingFace 配置。
        # Reject audio early when audio_config is explicitly None (audio
        # tower disabled, e.g. gemma-4-31B-it); otherwise the audio items
        # reach the scheduler and get_audio_feature() kills it. Models that
        # cannot process audio (no audio token, e.g. GLM-5.3-Flash) or
        # define their audio config differently (e.g. Phi-4 MM) are not
        # affected.
        hf_config = self.model_config.hf_config
        # [略过] 这个模型有没有专门的音频 token。
        declares_audio = getattr(
            # 一层层取，没有就得到 None。
            getattr(self.mm_processor, "mm_tokens", None), "audio_token", None
        )
        # [略过] 用户给了音频，但模型关闭了音频功能时，提前拒绝。四个条件：
        if (
            # 请求里有音频，
            has_valid_data(obj.audio_data)
            # 模型定义了音频 token，
            and declares_audio
            # 配置里有音频这一项，
            and hasattr(hf_config, "audio_config")
            # 但是内容为空，说明音频部分没有启用。
            and hf_config.audio_config is None
        ):
            # 报错。如果放过去，会让调度器崩溃，影响所有人。
            raise ValueError(
                f"Audio inputs are not supported by {self.served_model_name}"
            )

        # [略过] 是不是 MossVL 模型，它没有图像时也要走处理器。
        is_mossvl = (
            # 模型的类名，
            "MossVLForConditionalGeneration"
            # 在配置的架构列表里。
            in self.model_config.hf_config.architectures
        )
        # 要不要做多模态处理：首先得有处理器，
        should_run_mm_processor = self.mm_processor is not None and (
            # 并且请求带了图像等内容，或者是上面那个特殊模型。
            contains_mm_input or is_mossvl
        )

        # [略过] 整个 if 都是多模态处理。纯文本请求直接跳到下面的 else。
        if should_run_mm_processor:
            # 把单张图片包成列表，
            if obj.image_data is not None and not isinstance(obj.image_data, list):
                # 后面就只需处理列表一种情况。
                obj.image_data = [obj.image_data]
            # 视频同样处理。
            if obj.video_data is not None and not isinstance(obj.video_data, list):
                # 包成列表。
                obj.video_data = [obj.video_data]
            # 音频同样处理。
            if obj.audio_data is not None and not isinstance(obj.audio_data, list):
                # 包成列表。
                obj.audio_data = [obj.audio_data]
            # 确实带了内容，
            if contains_mm_input:
                # 检查数量有没有超过上限。
                self._validate_mm_limits(obj)
                # 只有生成请求才有这个字段。
                # mm_content_hashes is a GenerateReqInput field; EmbeddingReqInput
                # has no such attribute.
                if isinstance(obj, GenerateReqInput):
                    # 整理用户提供的内容校验值。
                    self._normalize_mm_content_hashes(obj)

            # 处理结果，先留空。
            mm_inputs = None
            # 决定给处理器文本还是 token id：
            mm_processor_input = (
                # 给 token id，
                input_ids
                # 条件是处理器更喜欢 token id，而且手里有。
                if self.mm_processor.prefer_tokenized_input and input_ids is not None
                # 否则优先给文本，没有文本才给 token id。
                else (input_text or input_ids)
            )

            # 判断图像由谁处理。满足一条就在这里准备：
            if (
                # 没有单独部署编码器（普通情况），
                not get_disagg().language_only
                # 或者编码器把结果发回分词进程。
                or get_disagg().encoder_transfer_backend == "zmq_to_tokenizer"
            ):
                # 编码器是单独部署的，
                if get_disagg().language_only:
                    # 就等它发来编码好的特征。
                    mm_inputs = await self.mm_receiver.recv_mm_data(
                        # 原始请求。
                        request_obj=obj,
                        # 处理器，用来把特征和文本对上。
                        mm_processor=self.mm_processor,
                        # 文本或 token id。
                        prompt=mm_processor_input,
                        # 是否真的要等。
                        need_wait_for_mm_inputs=obj.need_wait_for_mm_inputs,
                    )
                    # 本该收到却没收到，就报错，不要悄悄在本地重算。
                    _reject_missing_dispatched_encoder_embedding(obj, mm_inputs)
                # 没有现成的特征，需要自己处理。
                if mm_inputs is None:
                    # 本来应该由编码器处理的，打条警告。
                    if get_disagg().language_only:
                        logger.warning(
                            "Encoder embedding not available, "
                            "falling back to local mm processing"
                        )
                    # 在本地处理图像：缩放、切块、归一化，并算出图像占多少个 token。
                    mm_inputs = await self.mm_processor.process_mm_data_async(
                        # 图片。
                        image_data=obj.image_data,
                        # 音频。
                        audio_data=obj.audio_data,
                        # 文本或 token id。
                        input_text=mm_processor_input,
                        # 原始请求，里面还有其他选项。
                        request_obj=obj,
                        # 最大输入长度，防止图像太多撑爆。
                        max_req_input_len=self.max_req_input_len,
                    )
            # 编码器单独部署，并且结果直接发给调度器的情况：
            elif (
                # 本实例只跑语言模型，
                get_disagg().language_only
                # 传输方式，
                and get_disagg().encoder_transfer_backend
                # 是直接发给调度器的两种之一，
                in ["zmq_to_scheduler", "mooncake"]
                # 但这个请求没有派给编码器。
                and not obj.need_wait_for_mm_inputs
            ):
                # 那就在本地处理，与上面相同。
                # In language_only mode with zmq_to_scheduler/mooncake, if we didn't dispatch
                # to encoder (e.g., only one image), process locally like non-language_only mode
                mm_inputs = await self.mm_processor.process_mm_data_async(
                    # 图片。
                    image_data=obj.image_data,
                    # 音频。
                    audio_data=obj.audio_data,
                    # 文本或 token id。
                    input_text=mm_processor_input,
                    # 原始请求。
                    request_obj=obj,
                    # 最大输入长度。
                    max_req_input_len=self.max_req_input_len,
                )

            # 处理器给出了新的 token id（图像的位置已经展开成多个占位 token），
            if mm_inputs and mm_inputs.input_ids is not None:
                # 就用新的代替。
                input_ids = mm_inputs.input_ids
            # 处理器也给出了分段编号，
            if mm_inputs and mm_inputs.token_type_ids is not None:
                # 取出来。
                token_type_ids = mm_inputs.token_type_ids
                # 如果是张量，
                if not isinstance(token_type_ids, list):
                    # 就压平并转成普通列表。
                    token_type_ids = token_type_ids.flatten().tolist()
            # 用户传了已经废弃的字段，只打一条警告。
            # Routing hints are not proof of feature identity. Actual contents
            # remain authoritative even if a caller reuses a stale hash.
            if isinstance(obj, GenerateReqInput) and obj.mm_hashes:
                logger.warning(
                    "mm_hashes no longer override multimodal cache identities; "
                    "the server hashes actual encoder inputs."
                )
            # 有图像等内容，
            if mm_inputs and mm_inputs.mm_items:
                # 算好它们的缓存标识，这样相同的图片才能命中前缀缓存。
                self.mm_processor.finalize_cache_identities(mm_inputs)
            # 生成请求，
            if mm_inputs and isinstance(obj, GenerateReqInput):
                # 附上路由标签，供外部调度系统使用。
                attach_mm_routing_labels(
                    # 按图像、视频、音频分好类。
                    mm_inputs.mm_items, obj.mm_routing_labels_by_modality()
                )
            # 是否提前算好内容哈希，三个条件：
            if (
                # 环境变量开启了，
                envs.SGLANG_MM_PRECOMPUTE_HASH.get()
                # 有处理结果，
                and mm_inputs
                # 结果里有内容。
                and mm_inputs.mm_items
            ):
                # 放到线程池里计算，不阻塞其他请求。
                await self.mm_processor.hash_executor.set_pad_values(mm_inputs.mm_items)
        else:
            # 纯文本请求走这里，没有多模态内容。
            mm_inputs = None

        # 检查长度等是否合法：输入加上要生成的长度，不能超过模型上限。
        self._validate_one_request(obj, input_ids)
        # 组装成要发给调度器的对象，同时解析采样参数。
        return self._create_tokenized_object(
            # 前面准备好的各项内容。
            obj, input_text, input_ids, input_embeds, mm_inputs, token_type_ids
        )

    # [略过] 【干什么】合并图片内容的校验值（两个来源），并检查是否矛盾。
    @staticmethod
    def _normalize_mm_content_hashes(obj: GenerateReqInput) -> None:
        """Merge Native/OpenAI content identities and validate their alignment."""
        from sglang.srt.multimodal.cache import parse_content_hash
        from sglang.srt.multimodal.media_io import ImageData

        # 图片列表，没有就是空列表。
        images = obj.image_data or []
        # 用户在参数里直接给的。
        explicit = obj.mm_content_hashes
        # 放在图片对象里面的。
        inline = [
            image.content_hash if isinstance(image, ImageData) else None
            for image in images
        ]
        # 两边都没有。
        if explicit is None and not any(inline):
            # 不用处理。
            return
        # 只有图片对象里有。
        if explicit is None:
            # 用它。
            explicit = inline
        # 数量和图片对不上。
        if len(explicit) != len(images):
            # 报错。
            raise ValueError(
                f"mm_content_hashes has {len(explicit)} entries for "
                f"{len(images)} images"
            )

        # 存放合并结果。
        normalized = []
        # 逐张图片处理。
        for index, (provided, embedded) in enumerate(zip(explicit, inline)):
            # 统一格式。
            provided = parse_content_hash(provided)
            # 统一格式。
            embedded = parse_content_hash(embedded)
            # 两边都有却不一样。
            if provided is not None and embedded is not None and provided != embedded:
                # 报错。
                raise ValueError(f"Conflicting content hashes for image_data[{index}]")
            # 哪边有就用哪边。
            normalized.append(provided or embedded)
        # 写回请求。
        obj.mm_content_hashes = normalized

    # 【干什么】请求发给 GPU 之前，在主进程里先检查一遍。不合法就马上报错。
    # 【何时被调用】每条请求分词之后。
    # 怎么读：核心是两个长度检查（"输入太长"和"输入+输出太长"），
    #         其余都是各种可选功能的检查。
    def _validate_one_request(
        # 请求，以及分好的 token id。
        self, obj: Union[GenerateReqInput, EmbeddingReqInput], input_ids: List[int]
    ) -> None:
        """Validates that the input token count and the requested token count doesn't exceed the model's context length."""
        # [略过] 某种特殊的编码器模式。
        # FIXME: unify the length validation logic with the one in the scheduler.
        if get_exec().features.enable_encoder_swa_bounded_replay:
            # 只支持 NVIDIA 显卡。
            if obj.image_data is not None and not get_platform().is_cuda:
                # 报错。
                raise ValueError(
                    "encoder SWA replay supports image requests only on CUDA"
                )
            # 这种模式不支持视频、音频等。
            if any(
                value is not None
                for value in (
                    obj.video_data,
                    obj.audio_data,
                    obj.input_embeds,
                    obj.positional_embed_overrides,
                )
            ):
                # 报错。
                raise ValueError(
                    "encoder SWA replay does not support video, audio, input_embeds, "
                    "or positional_embed_overrides"
                )
        # [略过] 决策类模型的专门检查。
        # A decision layout indexes the whole prompt, so it is checked before any
        # truncation below could cut the prompt.
        self._validate_joint_schema_request(obj, input_ids)
        # 模型的最大长度。
        _max_req_len = self.context_len
        # 输入有多少 token。直接给向量时没有 token id，算 0。
        input_token_num = len(input_ids) if input_ids is not None else 0
        # 加上预留的。
        input_token_num += self.num_reserved_tokens

        # 检查 1：输入本身就太长。等于也不行，因为至少要留一个位置给输出。
        # Validate input length
        if input_token_num >= self.context_len:
            # 允许自动截断。
            if self.allow_auto_truncate:
                logger.warning(
                    f"The input ({input_token_num} tokens) is longer than the "
                    f"model's context length ({self.context_len} tokens). "
                    "Truncating the input."
                )
                # 直接删掉末尾多出来的部分（在原列表上改）。
                del input_ids[_max_req_len:]
                # 重新数一遍。
                input_token_num = len(input_ids)
            # 不允许截断。
            else:
                # 报错，说明输入多长、上限多少。
                raise ValueError(
                    f"The input ({input_token_num} tokens) is longer than the "
                    f"model's context length ({self.context_len} tokens)."
                )

        # 用户要求最多生成多少个。
        # Validate total tokens (input + max_new_tokens)
        max_new_tokens = obj.sampling_params.get("max_new_tokens")
        # 检查 2：输入 + 要生成的，超过上限。
        # [例] 上限 4096，输入 4000，要生成 200 → 4200 > 4096，不行。
        if (
            self.validate_total_tokens
            and max_new_tokens is not None
            and (max_new_tokens + input_token_num) > _max_req_len
        ):
            # 允许自动调整。
            if self.allow_auto_truncate:
                logger.warning(
                    f"Requested token count ({input_token_num} input + {max_new_tokens} new) "
                    f"exceeds the model's context length ({self.context_len} tokens). "
                    "Truncating max_new_tokens."
                )
                # 把要生成的数量减到刚好放得下。上例中变成 96。
                obj.sampling_params["max_new_tokens"] = max(
                    0, _max_req_len - input_token_num
                )
            # 不允许调整。
            else:
                # 算出总数，放进报错信息。
                total_tokens = max_new_tokens + input_token_num
                # 告诉用户具体数字，以及怎么改。
                error_msg = (
                    f"Requested token count exceeds the model's maximum context length "
                    f"of {self.context_len} tokens. You requested a total of {total_tokens} "
                    f"tokens: {input_token_num} tokens from the input messages and "
                    f"{max_new_tokens} tokens for the completion. Please reduce the number "
                    f"of tokens in the input messages or the completion to fit within the limit."
                )
                # 报错。
                raise ValueError(error_msg)

        # 向量请求发给了生成模型。
        # Validate embedding requests
        if isinstance(obj, EmbeddingReqInput) and self.is_generation:
            # 报错，提示启动时要加参数。
            raise ValueError(
                "This model does not appear to be an embedding model by default. "
                "Please add `--is-embedding` when launching the server or try another model."
            )

        # 向量请求。
        # Validate Matryoshka embeddings
        if isinstance(obj, EmbeddingReqInput):
            # 检查要求的维度是否合法。
            self._validate_for_matryoshka_dim(obj)

        # [略过] 检查要取哪些位置的隐藏状态。
        self._validate_token_indices_to_pool(obj, input_ids)

        # 生成请求才有的字段。
        # Validate generation-specific fields
        if isinstance(obj, GenerateReqInput):
            # 检查"指定要看哪些 token 的概率"。
            self._validate_token_ids_logprob(obj)
            # 检查"每个位置返回前几名"。
            self._validate_top_logprobs_num(obj)
            # 检查"从哪个位置开始返回概率"。
            self._validate_logprob_start_len(obj)
            # [略过] 用户要求返回哪些隐藏状态。
            requested_hidden_mode = get_request_return_hidden_states_mode(
                obj.return_hidden_states
            )
            # [略过] 服务启动时允许到什么程度。
            server_hidden_mode = get_server_return_hidden_states_mode()
            # [略过] 要求超过了允许范围。
            if requested_hidden_mode > server_hidden_mode:
                # [略过] 服务允许一部分，但不够。
                if server_hidden_mode.need_capture():
                    # [略过] 报错。
                    raise ValueError(
                        "The requested return_hidden_states mode exceeds the "
                        f"server maximum `{get_exec().features.return_hidden_states_mode}`. "
                        "Please launch with `--return-hidden-states-mode full` "
                        "to allow return_hidden_states=True."
                    )
                # [略过] 服务完全没开这个功能。
                raise ValueError(
                    "The server is not configured to return hidden states. "
                    "Please set `--return-hidden-states-mode last`, "
                    "`--return-hidden-states-mode full`, or the legacy "
                    "`--enable-return-hidden-states` flag."
                )
            # 用了自定义的 logits 处理函数，但服务没有开启。它会执行用户的代码，
            # 所以默认关闭。
            if (
                obj.custom_logit_processor
                and not get_exec().features.enable_custom_logit_processor
                and obj.custom_logit_processor != UOCR_PAGE_GUARD_PROCESSOR
            ):
                # 报错。
                raise ValueError(
                    "The server is not configured to enable custom logit processor. "
                    "Please set `--enable-custom-logit-processor` to enable this feature."
                )
            # [略过] 要求返回候选 token，但自定义处理函数不支持。
            if (
                obj.return_sampling_mask
                and obj.custom_logit_processor
                and not supports_sampling_mask(obj.custom_logit_processor)
            ):
                # [略过] 报错。
                # Reject before scheduling so aborted requests cannot execute
                # unsupported processors during sampling batch preparation.
                raise ValueError(
                    "return_sampling_mask only supports DisallowedTokensLogitsProcessor "
                    "among custom logit processors."
                )
            # [略过] 设了候选 token 的返回方式，却没有要求返回。
            if obj.sampling_logprobs_mode is not None and not obj.return_sampling_mask:
                # [略过] 报错。
                raise ValueError(
                    "sampling_logprobs_mode can only be set when "
                    "return_sampling_mask=true."
                )
            # [略过] 要求用压平格式，却没有要求返回。
            if obj.return_flat_raw_sampling_mask and not obj.return_sampling_mask:
                # [略过] 报错。
                raise ValueError(
                    "return_flat_raw_sampling_mask can only be set when "
                    "return_sampling_mask=true."
                )

    # [略过] 【干什么】决策类模型的专门检查：这类模型只能打分，不能生成。
    def _validate_joint_schema_request(
        # 请求和 token id。
        self, obj: Union[GenerateReqInput, EmbeddingReqInput], input_ids: List[int]
    ) -> None:
        """A Clef or Kev checkpoint scores the spans of a decision layout, and nothing else."""
        # 不是这类模型。
        if (
            self.model_config.joint_head_config is None
            and self.model_config.pointer_head is None
        ):
            # 不用检查。
            return
        # 发来的不是打分请求。
        if isinstance(obj, GenerateReqInput) or obj.decision_layout is None:
            # 健康检查除外。
            # Health checks only need a response, which is an empty embedding.
            if (
                isinstance(obj, EmbeddingReqInput)
                and isinstance(obj.rid, str)
                and obj.rid.startswith(HEALTH_CHECK_RID_PREFIX)
            ):
                # 放行。
                return
            # 报错，告诉用户该用哪个接口。
            raise ValueError(
                "This checkpoint answers schema decisions, send them to /v1/systemone"
            )
        # 算出输入最多多长。
        limit = max_joint_prompt_tokens(
            context_len=self.context_len,
            num_reserved_tokens=self.num_reserved_tokens,
            max_req_input_len=self.max_req_input_len,
            max_prefill_tokens=get_schedule().max_prefill_tokens,
        )
        # 太长。
        if len(input_ids) > limit:
            # 报错。
            raise ValueError(
                f"The prompt has {len(input_ids)} tokens, but this server scores "
                f"at most {limit} in one prefill"
            )
        # 解析一遍，格式不对会在这里报错。
        parse_decision_layout(obj.decision_layout, len(input_ids))

    # 【干什么】检查一条请求里的图片、视频、音频数量是否超过限制。
    def _validate_mm_limits(
        # 请求。
        self, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ) -> None:
        # 没有设限制。
        if not get_mm().limit_mm_data_per_request:
            # 不用检查。
            return

        # 逐种类型检查。[例] {"image": 4} 表示最多 4 张图。
        for modality, limit in get_mm().limit_mm_data_per_request.items():
            # 取出 image_data、video_data 或 audio_data。
            data = getattr(obj, f"{modality}_data", None)
            # 有数据。
            if data:
                # 列表就数个数，否则是 1 个。
                count = len(data) if isinstance(data, list) else 1
                # 超了。
                if count > limit:
                    # 报错。
                    raise ValueError(
                        f"{modality.capitalize()} count {count} exceeds limit {limit} per request."
                    )

    # 【干什么】检查要求的向量维度。
    # Matryoshka（套娃）：一种训练方法，向量只取前面一部分也能用。
    def _validate_for_matryoshka_dim(self, obj: EmbeddingReqInput) -> None:
        """Validate the request for Matryoshka dim if it has the field set."""
        # 没有要求。
        if obj.dimensions is None:
            # 不用检查。
            return

        # 模型不支持。
        if not self.model_config.is_matryoshka:
            # 报错：硬截断的结果没有意义。
            raise ValueError(
                f"Model '{self.model_config.model_path}' does not support matryoshka representation, "
                f"changing output dimensions will lead to poor results."
            )

        # 小于 1。
        if obj.dimensions < 1:
            # 报错。
            raise ValueError("Requested dimensions must be greater than 0")

        # 模型只支持几种固定的维度。
        if (
            self.model_config.matryoshka_dimensions
            and obj.dimensions not in self.model_config.matryoshka_dimensions
        ):
            # 报错，列出支持的维度。
            raise ValueError(
                f"Model '{self.model_config.model_path}' only supports {self.model_config.matryoshka_dimensions} matryoshka dimensions, "
                f"using other output dimensions will lead to poor results."
            )

        # 比模型本身的维度还大。
        if obj.dimensions > self.model_config.hidden_size:
            # 报错。
            raise ValueError(
                f"Provided dimensions are greater than max embedding dimension: {self.model_config.hidden_size}"
            )

    # 【干什么】检查"指定要看哪些 token 的概率"。
    def _validate_token_ids_logprob(self, obj: GenerateReqInput) -> None:
        # 取出字段。
        # Batch requests are split into per-request sub-objects before this
        # runs (normalize_batch_and_arguments + __getitem__), so the only
        # legal shape here is the per-request contract of
        # TokenizedGenerateReqInput.token_ids_logprob: a flat list of ints.
        token_ids_logprob = obj.token_ids_logprob
        # 没填。
        if not token_ids_logprob:
            # 不用检查。
            return
        # 必须是列表。
        if not isinstance(token_ids_logprob, list):
            # 报错。
            raise ValueError("token_ids_logprob must be a flat list of integers.")
        # 词表大小。
        vocab_size = self.model_config.vocab_size
        # 逐个检查。
        for token_id in token_ids_logprob:
            # 必须是整数。
            if not isinstance(token_id, int):
                # 报错。
                raise ValueError("token_ids_logprob must be a flat list of integers.")
            # 超出词表。
            # [坑] 不检查的话，GPU 上会越界访问，整批请求甚至整个进程都会受影响。
            if token_id < 0 or token_id >= vocab_size:
                # 报错。
                raise ValueError(
                    f"token_ids_logprob contains out-of-vocabulary token id "
                    f"{token_id}; valid range is [0, {vocab_size})."
                )

    # 【干什么】检查"每个位置返回前几名"。
    def _validate_top_logprobs_num(self, obj: GenerateReqInput) -> None:
        # 取出字段。
        # Invalid counts can corrupt the batch or fail torch.topk past the vocab size.
        top_logprobs_num = obj.top_logprobs_num
        # 不要概率，或者没填。
        if not obj.return_logprob or top_logprobs_num is None:
            # 不用检查。
            return
        # 词表大小。
        vocab_size = self.model_config.vocab_size
        # 必须是 0 到词表大小之间的整数。用 type() 是为了排除 True/False。
        if type(top_logprobs_num) is not int or not 0 <= top_logprobs_num <= vocab_size:
            # 报错。
            raise ValueError(
                f"top_logprobs must be an integer in [0, {vocab_size}], "
                f"got {top_logprobs_num!r}."
            )

    # [略过] 【干什么】检查"要取哪些位置的隐藏状态"。
    def _validate_token_indices_to_pool(
        self,
        # 请求。
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        # token id，可能没有。
        input_ids: Optional[List[int]],
    ) -> None:
        # 取出字段。
        # The forward indexes the prompt's hidden states with these positions;
        # an empty list or an out-of-range position crashes it.
        indices = obj.token_indices_to_pool
        # 没填。
        if indices is None:
            # 不用检查。
            return
        # 这个功能只看 prompt，不能同时生成。
        # Only a prompt-only request reads these positions; any other request
        # would ignore them.
        if obj.sampling_params.get("max_new_tokens") != 0:
            # 报错。
            raise ValueError("token_indices_to_pool requires max_new_tokens=0.")
        # 有 token id。
        if input_ids is not None:
            # 长度就是 token 个数。
            seq_len = len(input_ids)
        # 直接给了向量。
        elif obj.input_embeds is not None:
            # 长度就是向量个数。
            seq_len = len(obj.input_embeds)
        # 两个都没有。
        else:
            # 没法检查，跳过。
            return
        # 必须是非空列表，每一项都在范围内。
        if (
            not isinstance(indices, list)
            or not indices
            or any(type(i) is not int or not 0 <= i < seq_len for i in indices)
        ):
            # 报错。
            raise ValueError(
                "token_indices_to_pool must be a non-empty list of prompt "
                f"positions in [0, {seq_len}), got {indices!r}."
            )

    # 【干什么】检查"从哪个位置开始返回概率"。-1 表示只要输出部分的。
    def _validate_logprob_start_len(self, obj: GenerateReqInput) -> None:
        # 取出字段。
        # -1 means output tokens only; a lower value slices the prompt from its
        # end and fails an assert in the scheduler.
        logprob_start_len = obj.logprob_start_len
        # 不要概率，或者没填。
        if not obj.return_logprob or logprob_start_len is None:
            # 不用检查。
            return
        # 必须是不小于 -1 的整数。
        if type(logprob_start_len) is not int or logprob_start_len < -1:
            # 报错。
            raise ValueError(
                "logprob_start_len must be an integer >= -1, "
                f"got {logprob_start_len!r}."
            )

    # 【干什么】把用户请求变成调度器需要的格式。
    # 【何时被调用】分词和检查都通过之后。
    # [图] GenerateReqInput（用户视角：文本、各种可选写法）
    #        │  合并采样参数 → 检查 → 逐字段搬过去
    #        ▼
    #      TokenizedGenerateReqInput（调度器视角：token id、确定的参数）
    # 怎么读：前半段处理采样参数，后半段的长参数列表都是照搬。
    def _create_tokenized_object(
        self,
        # 用户的请求。
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        # prompt 原文。
        input_text: str,
        # 分好的 token id。
        input_ids: Optional[List[int]],
        # 直接给的输入向量。
        input_embeds: Optional[List[List[float]]] = None,
        # 处理好的图片等输入。
        mm_inputs=None,
        # 句子编号。
        token_type_ids: Optional[List[int]] = None,
    ) -> Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput]:
        """Create a tokenized request object from common parameters."""
        # 列表换成 64 位整数数组。每个数只占 8 字节，跨进程传输也更快。
        input_ids_arr: Optional[array[int]] = (
            array("q", input_ids) if input_ids is not None else None
        )
        # 模型有推荐的采样参数。
        # Parse sampling parameters
        # Note: if there are preferred sampling params, we use them if they are not
        # explicitly passed in sampling_params
        if self.preferred_sampling_params:
            # 推荐值在前，用户的在后：同名时用户的覆盖推荐的。
            sampling_kwargs = {**self.preferred_sampling_params, **obj.sampling_params}
        # 没有推荐值。
        else:
            # 复制一份，后面会修改，不能影响用户传进来的字典。
            sampling_kwargs = dict(obj.sampling_params)
        # [略过] 某种投机解码算法的默认值。
        if get_spec().speculative_algorithm == "DFLY":
            # [略过] 补上它的默认值。
            sampling_kwargs = resolve_hy4_dfly_sampling_defaults(
                sampling_kwargs,
                request_sampling=sampling_kwargs,
                architectures=self.model_config.hf_config.architectures,
            )
        # [略过] 请求最外层写了水印设置。
        if isinstance(obj, GenerateReqInput) and obj.watermark is not None:
            # [略过] 采样参数里也写了。
            if sampling_kwargs.get("watermark") is not None:
                # [略过] 报错，不知道该听谁的。
                raise ValueError(
                    "watermark must be provided either at the request top level or "
                    "inside sampling_params, not both"
                )
            # [略过] 放进采样参数。
            sampling_kwargs["watermark"] = obj.watermark
        # [略过] 限制思考部分的长度。
        if isinstance(obj, GenerateReqInput) and obj.max_thinking_tokens is not None:
            # [略过] 复制一份再改。
            sampling_kwargs = dict(sampling_kwargs)
            # [略过] 取出自定义参数，没有就新建。
            custom_params = dict(sampling_kwargs.get("custom_params") or {})
            # [略过] 写入长度限制。
            custom_params["thinking_budget"] = obj.max_thinking_tokens
            # [略过] 放回去。
            sampling_kwargs["custom_params"] = custom_params
        # 字典变成 SamplingParams 对象。
        sampling_params = self.sampling_params_class(**sampling_kwargs)
        # 整理：例如把停止词变成列表，并算出它们最长占多少 token。
        sampling_params.normalize(self.tokenizer)
        # 检查取值范围，例如 temperature 不能是负数。
        sampling_params.verify(self.model_config.vocab_size)
        # 检查水印设置。
        _validate_watermark_request(sampling_params)

        # 生成请求。
        # Build return object
        if isinstance(obj, GenerateReqInput):
            # 会话参数：有就转成对象。
            session_params = (
                SessionParams(**obj.session_params) if obj.session_params else None
            )

            # [略过] PD 分离：prefill 和 decode 靠这个编号配对。
            bootstrap_room = obj.bootstrap_room
            # [略过] 没给编号，并且用的是测试用的假传输。
            if (
                bootstrap_room is None
                and get_disagg().disaggregation_transfer_backend == "fake"
            ):
                # [略过] 自动给一个编号。
                bootstrap_room = self.fake_bootstrap_room_counter
                # [略过] 下次用下一个。
                self.fake_bootstrap_room_counter += 1

            # [略过] 有替换用的向量。
            if obj.positional_embed_overrides is not None:
                # [略过] 检查维度是否正确。
                validate_positional_embed_overrides(
                    obj.positional_embed_overrides,
                    hidden_size=self.model_config.hidden_size,
                )

            # 逐字段搬到新对象。
            tokenized_obj = self.tokenized_generate_req_type(
                # prompt 原文。
                input_text=input_text,
                # prompt 的 token id。
                input_ids=input_ids_arr,
                # 处理好的图片等输入。
                mm_inputs=mm_inputs,
                # 解析并检查过的采样参数。
                sampling_params=sampling_params,
                # 是否返回 logprob
                return_logprob=obj.return_logprob,
                # 从哪个位置开始返回 logprob
                logprob_start_len=obj.logprob_start_len,
                # 每个位置返回前几名
                # A logprob batch gathers every request's count, including disabled ones.
                top_logprobs_num=obj.top_logprobs_num if obj.return_logprob else 0,
                # 指定要看哪些 token 的概率
                token_ids_logprob=obj.token_ids_logprob,
                # 是否返回候选 token
                return_sampling_mask=obj.return_sampling_mask,
                # 候选 token 概率的返回方式
                sampling_logprobs_mode=obj.sampling_logprobs_mode or "selected",
                # prompt 的 logprob 是否用压平格式
                return_flat_raw_top_logprobs=obj.return_flat_raw_top_logprobs,
                # 是否流式返回
                stream=obj.stream,
                # 请求编号
                rid=obj.rid,
                # 结果送回的地址
                http_worker_ipc=obj.http_worker_ipc,
                # PD 分离：prefill 端地址
                bootstrap_host=obj.bootstrap_host,
                # PD 分离：prefill 端端口
                bootstrap_port=obj.bootstrap_port,
                # PD 分离：配对编号
                bootstrap_room=bootstrap_room,
                # LoRA 编号
                lora_id=obj.lora_id,
                # LoRA 的名字。这里用的是请求里填的 lora_path。
                lora_name=obj.lora_path,
                # 直接给的输入向量。
                input_embeds=input_embeds,
                # 要替换到指定位置的向量。
                positional_embed_overrides=obj.positional_embed_overrides,
                # 会话编号
                session_id=obj.session_id,
                # 会话参数
                session_params=session_params,
                # 自定义的 logits 处理函数
                custom_logit_processor=obj.custom_logit_processor,
                # 是否需要思考
                require_reasoning=obj.require_reasoning,
                # 是否返回隐藏状态
                return_hidden_states=obj.return_hidden_states,
                # 是否返回 MoE 专家选择
                return_routed_experts=obj.return_routed_experts,
                # 专家选择从哪个位置开始返回
                routed_experts_start_len=obj.routed_experts_start_len,
                # 是否返回稀疏注意力选中的位置
                return_indexer_topk=obj.return_indexer_topk,
                # 指定由哪份 DP 副本处理
                routed_dp_rank=obj.routed_dp_rank,
                # PD 分离：由哪份 prefill 副本处理过
                disagg_prefill_dp_rank=obj.disagg_prefill_dp_rank,
                # 优先级
                priority=obj.priority,
                # KV 缓存提示
                kv_hints=obj.kv_hints,
                # 前缀缓存的额外区分标记。
                extra_key=obj.extra_key,
                # 缓存隔离标记
                cache_salt=obj.cache_salt,
                # 路由用的键，相同的尽量放在一起。
                routing_key=obj.routing_key,
                # 句子编号，cross-encoder 用它区分两段文本。
                token_type_ids=token_type_ids,
                # 是否要等编码器把图片特征送过来。
                need_wait_for_mm_inputs=obj.need_wait_for_mm_inputs,
                # [略过] 每个编码器分到几张图。
                num_items_assigned=obj.num_items_assigned,
                # 多条目打分的分隔位置
                multi_item_delimiter_indices=obj.multi_item_delimiter_indices,
                # 要读取结果的 token 位置
                token_indices_to_pool=obj.token_indices_to_pool,
                # [略过] 编码器的地址。
                encoder_urls=obj.encoder_urls,
                # 路由标签
                mm_routing_labels=obj.mm_routing_labels_by_modality(),
            )
        # 向量请求。
        elif isinstance(obj, EmbeddingReqInput):
            # [略过] 已经算好位置的替换向量。
            # Resolve unresolved embed overrides now that input_ids are available
            positional_embed_overrides = obj.positional_embed_overrides
            # [略过] 只给了占位 token，还没算出位置。
            if (
                positional_embed_overrides is None
                and obj.embed_overrides is not None
                and obj.embed_override_token_id is not None
            ):
                # [略过] 现在有 token id 了，可以算出位置。
                positional_embed_overrides = self._resolve_embed_overrides(
                    input_ids_arr, obj.embed_override_token_id, obj.embed_overrides
                )

            # [略过] 有替换用的向量。
            if positional_embed_overrides is not None:
                # [略过] 检查维度是否正确。
                validate_positional_embed_overrides(
                    positional_embed_overrides,
                    hidden_size=self.model_config.hidden_size,
                )

            # 逐字段搬到新对象。
            tokenized_obj = TokenizedEmbeddingReqInput(
                # 原文。
                input_text=input_text,
                # token id。
                input_ids=input_ids_arr,
                # 处理好的图片等输入。
                mm_inputs=mm_inputs,
                # 句子编号。
                token_type_ids=token_type_ids,
                # 采样参数。向量请求不采样，只是保持格式一致。
                sampling_params=sampling_params,
                # 要替换到指定位置的向量。
                positional_embed_overrides=positional_embed_overrides,
                # 请求编号
                rid=obj.rid,
                # 优先级
                priority=obj.priority,
                # 只保留向量的前多少维。
                dimensions=obj.dimensions,
                # 向量的返回格式。
                encoding_format=obj.encoding_format,
                # LoRA 编号
                lora_id=obj.lora_id,
                # LoRA 的名字。
                lora_name=obj.lora_path,
                # 结果送回的地址
                http_worker_ipc=obj.http_worker_ipc,
                # 是否返回池化后的隐藏状态。
                return_pooled_hidden_states=obj.return_pooled_hidden_states,
                # 多条目打分的分隔位置
                multi_item_delimiter_indices=obj.multi_item_delimiter_indices,
                # 要读取结果的 token 位置
                token_indices_to_pool=obj.token_indices_to_pool,
                # [略过] 决策类模型要打分的片段。
                decision_layout=obj.decision_layout,
            )

        # 把时间统计对象带上，调度器会接着往里面记。
        tokenized_obj.time_stats = self.rid_to_state[obj.rid].time_stats
        # 记下"分词完成"的时间。
        self.rid_to_state[obj.rid].time_stats.set_tokenize_finish_time()

        # 返回，下一步就是发给调度器。
        return tokenized_obj

    # [略过] 【干什么】找出占位 token 的位置，把向量一一对应上去。
    @staticmethod
    def _resolve_embed_overrides(
        # token id。
        input_ids: array[int],
        # 占位 token 的 id。
        token_id: int,
        # 要放上去的向量。
        embeds: List[torch.Tensor],
    ) -> PositionalEmbeds:
        # 找出所有占位 token 的位置。
        positions = [idx for idx, tok in enumerate(input_ids) if tok == token_id]
        # 数量对不上。
        if len(positions) != len(embeds):
            # 报错。
            raise ValueError(
                f"input contains {len(positions)} occurrences of "
                f"embed_override_token_id={token_id}, "
                f"but embed_overrides has {len(embeds)} entries."
            )
        # 返回向量和对应位置。
        return PositionalEmbeds(embeds=embeds, positions=positions)

    # 【干什么】一次把整批文本分词，比一条一条分词快。
    # 【何时被调用】_handle_batch_request 里，满足批量分词条件时。
    async def _batch_tokenize_and_process(
        # 一共几条，以及整批请求。
        self, batch_size: int, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ) -> List[Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput]]:
        """Handle batch tokenization for text inputs only."""
        logger.debug(f"Starting batch tokenization for {batch_size} text requests")

        # 没有任何文本，也就是全都直接给了 token id。
        # If batch does not have text nothing to tokenize
        # so lets construct the return object
        if not self._batch_has_text(batch_size, obj):
            # 不用分词，逐条检查并打包就行。
            # All requests already have input_ids, no need to tokenize
            return [await self._tokenize_one_request(obj[i]) for i in range(batch_size)]

        # 确认这一批可以批量分词。
        self._validate_batch_tokenization_constraints(batch_size, obj)

        # 拆成一条条请求。obj[i] 会返回第 i 条的子对象。
        # Collect requests and texts
        requests = [obj[i] for i in range(batch_size)]
        # 取出所有文本。
        texts = [req.text for req in requests]

        # 只要有一条是重排序请求，整批都按重排序处理。
        # Check if any request is a cross-encoder request
        is_cross_encoder_request = any(
            isinstance(req, EmbeddingReqInput) and req.is_cross_encoder_request
            for req in requests
        )

        # 一次调用，处理全部文本。
        # Batch tokenize all texts using unified method
        input_ids_list, token_type_ids_list = await self._tokenize_texts(
            texts, is_cross_encoder_request
        )

        # 存放结果。
        # Process all requests
        tokenized_objs = []
        # 逐条处理。
        for i, req in enumerate(requests):
            # 检查长度等是否合法。
            self._validate_one_request(obj[i], input_ids_list[i])
            # 取出这一条的句子编号，没有就是 None。
            token_type_ids = (
                token_type_ids_list[i] if token_type_ids_list is not None else None
            )
            # 打包成调度器需要的格式。两个 None 分别是输入向量和图片，这里都没有。
            tokenized_objs.append(
                self._create_tokenized_object(
                    req, req.text, input_ids_list[i], None, None, token_type_ids
                )
            )
        logger.debug(f"Completed batch processing for {batch_size} requests")
        # 返回一批打包好的请求。
        return tokenized_objs

    # 【干什么】检查这一批能不能批量分词。
    def _validate_batch_tokenization_constraints(
        # 几条，以及整批请求。
        self, batch_size: int, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ) -> None:
        """Validate constraints for batch tokenization processing."""
        # 逐条检查。
        for i in range(batch_size):
            # 带图片的要走专门的处理流程。
            if self.is_generation and obj[i].contains_mm_input():
                # 报错。
                raise ValueError(
                    "For multimodal input processing do not set `enable_tokenizer_batch_encode`."
                )
            # 已经是 token id。
            if obj[i].input_ids is not None:
                # 报错：不能和文本混在一批里。
                raise ValueError(
                    "Batch tokenization is not needed for pre-tokenized input_ids. Do not set `enable_tokenizer_batch_encode`."
                )
            # 直接给了向量。
            if obj[i].input_embeds is not None:
                # 报错。
                raise ValueError(
                    "Batch tokenization is not needed for input_embeds. Do not set `enable_tokenizer_batch_encode`."
                )

    # 【干什么】这一批里有没有需要分词的内容。
    def _batch_has_text(
        # 几条，以及整批请求。
        self, batch_size: int, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ) -> bool:
        """Check if any request in the batch contains text input."""
        # 逐条看。
        for i in range(batch_size):
            # 有文本。
            if obj[i].text:
                # 需要分词。
                return True
            # 有图片。
            elif self.is_generation and obj[i].contains_mm_input():
                # 也需要处理。
                return True

        # 都没有。
        return False

    # 【干什么】决定这一批是"整批处理"还是"逐条处理"。
    def _should_use_batch_tokenization(self, batch_size, requests) -> bool:
        """Return True if we should run the tokenizer in batch mode.

        Current policy:
        - Respect explicit server flag `enable_tokenizer_batch_encode`.
        - Or, if no request has text or multimodal input (all use pre-tokenized input_ids or input_embeds), batch the requests without tokenization.
        - Batch tokenization does not support DP attention yet, and it will make everything goes to the first rank currently
        """
        # 条件：用户打开了批量分词；
        # 或者根本不需要分词，并且没有开 DP（整批消息会全部交给同一份 DP 副本，
        # 负载不均）。
        return batch_size > 0 and (
            get_serving().enable_tokenizer_batch_encode
            or (
                (not get_parallel().attn_dp_enabled)
                and (not self._batch_has_text(batch_size, requests))
            )
        )

    # 【干什么】把分好词的一条请求真正发给调度器。
    # 【何时被调用】generate_request 分词完成之后。
    # 【副作用】往 socket 写一条消息；把 ReqState 标记为 dispatched。
    # 怎么读：去掉多模态和统计，核心只有四步：
    #          检查是否已取消 → 打包 → _dispatch_to_scheduler → 标记已发送
    async def _send_one_request(
        self,
        # 分好词的请求。
        tokenized_obj: Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput],
    ):
        # [略过] 已经占用的多模态传输资源，失败时要归还。
        prepared_mm_items = []
        # [略过] 同上，用于位置向量。
        prepared_embeds = []
        # 是否真的发出去了，finally 里靠它判断。
        dispatched = False
        try:
            # [略过] 等多模态特征的搬运准备做完。
            prepared_mm_items = (
                # [略过] 多模态特征的搬运准备，纯文本请求这里没有东西要做。
                await self.cuda_vmm_feature_transport.prepare_for_dispatch_async(
                    # 外面包一层元组，因为这个函数按"一批"来处理。
                    (tokenized_obj.mm_inputs,)
                )
            )
            # 分词需要时间，用户可能在这期间就取消了。取消了就不必再发。
            # [并发] 从这里到真正发送之间没有 await，别的协程插不进来，
            #        所以不会出现"检查时还没取消，发送前却被取消"的情况。
            if self._skip_dispatch_if_aborted(tokenized_obj.rid):
                # 归还显存共享资源。
                self._cancel_cuda_ipc_features((tokenized_obj,))
                # 直接结束，不发送。之后由 _wait_one_response 给用户一个"已取消"的结果。
                return
            # [略过] 准备位置向量的传输。
            prepared_embeds = self.positional_embeds_transport.prepare_for_dispatch(
                # 同样按"一批"传入。
                (tokenized_obj,)
            )
            # 记录"开始发送"的时间。
            tokenized_obj.time_stats.set_api_server_dispatch_time()
            # [略过] KV 缓存检查工具，默认是 None。
            if (hook := self.canary_info_hook) is not None:
                # 通知它有请求要发出了。
                hook.on_request_dispatched(
                    # 传入状态表和请求。
                    rid_to_state=self.rid_to_state, tokenized_obj=tokenized_obj
                )
            # [略过] 把图像特征放进共享内存，消息里只带指针。纯文本不受影响。
            tokenized_obj = wrap_shm_features(tokenized_obj)
            # 打包前先留一份 time_stats：下面会把它换成序列化后的字节，
            # 而主进程之后还要用原来的。
            time_stats = tokenized_obj.time_stats
            # 把 time_stats 等不能直接序列化的字段先用 pickle 打包。
            tokenized_obj.wrap_pickle_fields()
            # 真正发送。
            self._dispatch_to_scheduler(tokenized_obj)
            # [状态] ReqState.dispatched: False → True
            #        作用：之后要取消时，就知道必须通知调度器，不能只在本地删掉。
            self._mark_state_dispatched(tokenized_obj.rid)
            # 标记成功，finally 就不会去归还资源了。
            dispatched = True
            # [略过] 多模态编码器分离部署时用。
            # 取出并删除对应的事件。普通请求没有，得到 None。
            dispatch_ready = self.encoder_dispatch_ready.pop(tokenized_obj.rid, None)
            # 有的话，
            if dispatch_ready is not None:
                # 通知编码器那边："请求已经到调度器了，可以发特征了"。
                dispatch_ready.set()
            # 把打包前的 time_stats 放回来，主进程还要继续用。
            tokenized_obj.time_stats = time_stats
            # 记录"发送完成"的时间。
            tokenized_obj.time_stats.set_api_server_dispatch_finish_time()
        finally:
            # 没发成功（出错或被取消），归还前面占用的多模态资源。
            if not dispatched:
                # 归还图像特征占用的资源。
                self.cuda_vmm_feature_transport.cancel_for_dispatch(prepared_mm_items)
                # 归还位置向量占用的资源。
                self.positional_embeds_transport.cancel_for_dispatch(prepared_embeds)

    # 【干什么】发送之前，去掉已经被用户取消的请求。
    def _drop_aborted_before_dispatch(self, tokenized_objs):
        """Return *tokenized_objs* without the requests aborted before dispatch.

        Call it after a batch's last await before dispatch; it releases the
        dropped requests' multimodal features.
        """
        # 找出已取消的请求编号。
        aborted_rids = {
            tokenized_obj.rid
            for tokenized_obj in tokenized_objs
            if self._skip_dispatch_if_aborted(tokenized_obj.rid)
        }
        # 没有被取消的。
        if not aborted_rids:
            # 原样返回。
            return tokenized_objs
        # 挑出被取消的请求对象。
        aborted = [
            tokenized_obj
            for tokenized_obj in tokenized_objs
            if tokenized_obj.rid in aborted_rids
        ]
        # [略过] 释放它们占用的图片特征空间。
        # Cancelled items are skipped if a failed dispatch cancels them again.
        self.cuda_vmm_feature_transport.cancel_for_dispatch(
            [
                item
                for tokenized_obj in aborted
                if tokenized_obj.mm_inputs is not None
                for item in tokenized_obj.mm_inputs.mm_items
            ]
        )
        # [略过] 释放另一种传输方式占用的空间。
        self._cancel_cuda_ipc_features(aborted)
        # 只返回没被取消的。
        return [
            tokenized_obj
            for tokenized_obj in tokenized_objs
            if tokenized_obj.rid not in aborted_rids
        ]

    # 【干什么】发送前检查：如果用户已经取消，返回 True，不要再发。
    # [坑] 不检查会怎样：取消消息可能先到调度器，调度器找不到这个请求就忽略了；
    #      随后请求才到，就会一直跑到结束，没人能取消它。
    def _skip_dispatch_if_aborted(self, rid: str) -> bool:
        """Return True if *rid* was aborted before it could be dispatched.

        The scheduler drops an AbortReq for a rid it has not received yet, and
        abort_request never resends one, so dispatching such a request would let
        it run unaborted. It is not dispatched (its encoder hand-off is released
        as on a failed dispatch); _wait_one_response finishes it.
        """
        # 查出这个请求的状态。
        state = self.rid_to_state.get(rid)
        # 没有登记，或者没有被取消，
        if state is None or not state.abort_sent:
            # 就正常发送。
            return False
        # [略过] 编码器那边可能还在等通知，
        dispatch_ready = self.encoder_dispatch_ready.pop(rid, None)
        # 有的话，
        if dispatch_ready is not None:
            # 放它走，避免一直等下去。
            dispatch_ready.set()
        # 已经取消，不要再发。
        return True

    # [略过] 【干什么】归还图片特征占用的共享显存。请求没有发出去，不会有别人来归还。
    def _cancel_cuda_ipc_features(self, tokenized_objs) -> None:
        """Return the CUDA IPC feature slices preprocessing published for
        requests that are never dispatched: no scheduler acknowledges them."""
        # 取出共享显存池，不一定有。
        pool = getattr(self.mm_processor, "cudaipc_mmfeature_pool", None)
        # 没有。
        if pool is None:
            # 不用做。
            return
        # 逐条请求处理。
        for tokenized_obj in tokenized_objs:
            # 没有图片。
            if tokenized_obj.mm_inputs is None:
                # 跳过。
                continue
            # 逐张图片处理。
            for item in tokenized_obj.mm_inputs.mm_items:
                # 两种可能存放特征的地方。
                for tensor in (item.feature, item.precomputed_embeddings):
                    # 确实是用共享显存传的。
                    if isinstance(tensor, CudaIpcTensorTransportProxy):
                        # 归还。
                        pool.cancel_proxy(tensor)

    # 【干什么】记下"这个请求已经在调度器那边了"。
    def _mark_state_dispatched(self, rid: str):
        """Record that *rid* reached the scheduler.

        Only dispatched requests are aborted (not discarded) by the
        handler-failure cleanup; see _release_req_states_on_failure.
        """
        # 查出状态。
        state = self.rid_to_state.get(rid)
        # 可能已经被清理了，先确认还在。
        if state is not None:
            # 标记为已发送。
            state.dispatched = True

    # 【干什么】把一批请求合成一条消息发给调度器。
    # 和 _send_one_request 做的事一样，只是一次发一批，省掉多次收发。
    # 怎么读：去掉图片和统计后只有四步：
    #         去掉已取消的 → 合成一批 → 发送 → 标记已发送
    async def _send_batch_request(
        self,
        # 分好词的一批请求。
        tokenized_objs: List[
            Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput]
        ],
    ):
        """Send a batch of tokenized requests as a single batched request to the scheduler."""
        # [略过] 已准备好的图片特征，出错时要释放。
        prepared_mm_items = []
        # [略过] 已准备好的向量，出错时要释放。
        prepared_embeds = []
        # 是否已经发出去。
        dispatched = False
        try:
            # [略过] 把图片特征放进共享显存。没有图片时什么也不做。
            prepared_mm_items = (
                await self.cuda_vmm_feature_transport.prepare_for_dispatch_async(
                    tokenized_obj.mm_inputs for tokenized_obj in tokenized_objs
                )
            )
            # 上面有 await，等待期间用户可能取消了请求，所以要再检查一次。
            tokenized_objs = self._drop_aborted_before_dispatch(tokenized_objs)
            # 全都取消了。
            if not tokenized_objs:
                # 不用发了。
                return
            # [略过] 准备替换用的向量。
            prepared_embeds = self.positional_embeds_transport.prepare_for_dispatch(
                tokenized_objs
            )

            # 记下发送时间。
            set_time_batch(tokenized_objs, "set_api_server_dispatch_time")
            # [略过] 调试用的检查。
            if (hook := self.canary_info_hook) is not None:
                # [略过] 逐条处理。
                for tokenized_obj in tokenized_objs:
                    # [略过] 调用检查函数。
                    hook.on_request_dispatched(
                        rid_to_state=self.rid_to_state, tokenized_obj=tokenized_obj
                    )
            # 先保存时间统计对象，下一步会把它转成字节。
            time_stats = [tokenized_obj.time_stats for tokenized_obj in tokenized_objs]
            # 逐条处理。
            for tokenized_obj in tokenized_objs:
                # 把普通方式传不了的字段转成字节。用 pickle 传输时什么也不做。
                tokenized_obj.wrap_pickle_fields()

            # 是生成请求。
            if isinstance(tokenized_objs[0], TokenizedGenerateReqInput):
                # 合成一批生成请求。
                batch_req = self.batch_tokenized_generate_req_type(batch=tokenized_objs)
            # 是向量请求。
            else:
                # 合成一批向量请求。
                batch_req = BatchTokenizedEmbeddingReqInput(batch=tokenized_objs)

            # 发给调度器。
            self._dispatch_to_scheduler(batch_req)
            # 逐条处理。
            for tokenized_obj in tokenized_objs:
                # 标记为已发送。以后要取消它，就必须通知调度器了。
                self._mark_state_dispatched(tokenized_obj.rid)
            # 走到这里说明发送成功。
            dispatched = True
            # 逐条处理。
            for tokenized_obj, time_stat in zip(tokenized_objs, time_stats):
                # 换回原来的时间统计对象，本进程后面还要用。
                tokenized_obj.time_stats = time_stat
            # 记下发送完成的时间。
            set_time_batch(tokenized_objs, "set_api_server_dispatch_finish_time")
        finally:
            # 中途出错或提前返回，没有发出去。
            if not dispatched:
                # [略过] 释放图片特征。
                self.cuda_vmm_feature_transport.cancel_for_dispatch(prepared_mm_items)
                # [略过] 释放向量。
                self.positional_embeds_transport.cancel_for_dispatch(prepared_embeds)

    # 【干什么】客户端来不及读，积压了好几段，把它们合成一段再给它。
    # [例] 积压了 "你"、"好"、"吗" → 合成 "你好吗" 一次返回。
    def _coalesce_streaming_chunks(
        self,
        # 积压的各段结果。
        out_list: list,
        # 请求编号，写日志用。
        rid: str,
        # 用户自定义的、每个 token 一项的字段名。
        customized_info_keys: Optional[Iterable[str]] = None,
    ) -> dict:
        """Coalesce multiple incremental streaming chunks into one.

        Both text and output_ids are incremental deltas, so we concatenate them;
        all other fields (meta_info, etc.) are taken from the last chunk.
        """
        # 积压太多，打印警告。
        if len(out_list) >= 20:
            logger.warning(
                "Streaming backlog: rid=%s, coalescing %d queued chunks into one. "
                "This may inflate P99 ITL for affected requests.",
                rid,
                len(out_list),
            )
        # 以最后一段为基础，其他字段都用最新的。
        out = dict(out_list[-1])
        # 有 token id。
        if "output_ids" in out:
            # 依次接起来。
            out["output_ids"] = [id for chunk in out_list for id in chunk["output_ids"]]
        # 有文本。
        if "text" in out:
            # 依次接起来。
            out["text"] = "".join(chunk["text"] for chunk in out_list)
        # 有附加信息。
        if "meta_info" in out:
            # 取出每段的附加信息。
            meta_info_list = [chunk["meta_info"] for chunk in out_list]
            # 同样以最后一段为基础。
            meta_info = dict(meta_info_list[-1])
            # 其中每个 token 一项的字段（例如 logprob），不能只取最后一段。
            incremental_streaming_keys = set(_INCREMENTAL_STREAMING_META_INFO_KEYS)
            # 有自定义的。
            if customized_info_keys is not None:
                # 也加进来。
                incremental_streaming_keys.update(customized_info_keys)
            # 逐个字段处理。
            for key in incremental_streaming_keys:
                # 至少有一段包含这个字段。
                if any(key in m for m in meta_info_list):
                    # 依次接起来。
                    meta_info[key] = [
                        item for m in meta_info_list for item in m.get(key, [])
                    ]
            # 放回结果。
            out["meta_info"] = meta_info
        # 返回合并后的一段。
        return out

    # 【干什么】请求因为错误被中止时，决定怎么告诉用户。
    # 【返回】不是错误 → None；流式 → 原结果；非流式 → 抛出异常
    async def _handle_abort_finish_reason(
        self,
        # 准备返回的结果。
        out: dict,
        # 请求的状态。
        state: ReqState,
        # 是否流式。
        is_stream: bool,
    ) -> Optional[dict]:
        """Returns the output dict to yield (stream abort), None for normal flow;
        raises ValueError/HTTPException for non-stream aborts."""
        # 结束原因。
        finish_reason = out["meta_info"]["finish_reason"]

        # HTTP 状态码，只有出错时才有。
        status_code = finish_reason.get("status_code")
        # 不是中止，或者状态码不在 400-599 之间。
        if (
            finish_reason.get("type") != "abort"
            or status_code is None
            or not HTTPStatus.BAD_REQUEST <= status_code < 600
        ):
            # 按正常流程处理。
            return None

        # 登记表里仍然是我自己（而不是使用同一编号的新请求）。
        # A newer request may already be using the same rid.
        if self.rid_to_state.get(state.obj.rid) is state:
            # 删掉登记。
            del self.rid_to_state[state.obj.rid]

        # 释放对 LoRA 的占用。
        release_task = self._release_lora_once(state)
        # 确实有要释放的。
        if release_task is not None:
            # 等它完成。
            await release_task
        # 非流式：可以用异常表示失败。
        if not is_stream:
            # 400：用户的请求有问题。
            if status_code == HTTPStatus.BAD_REQUEST:
                # 外层会把它转成 400 响应。
                raise ValueError(finish_reason["message"])
            # 其他错误（例如 503）。
            raise fastapi.HTTPException(
                status_code=status_code, detail=finish_reason["message"]
            )
        # 流式：HTTP 响应已经开始，不能再改状态码，只能把错误放在内容里。
        return out

    # 【干什么】请求结束后，不再占用它的 LoRA。保证每条请求只释放一次。
    # 每个 LoRA 有一个计数：有多少请求正在用。减到 0 才允许卸载。
    def _release_lora_once(self, state: ReqState) -> Optional[asyncio.Task]:
        """Schedule at most one LoRA release per state, returning the new task if any."""
        # 已经释放过。
        if state.lora_released:
            # 不能再减，否则计数会出错。
            return None
        # 没用 LoRA。
        if not (self.enable_lora and state.obj.lora_path):
            # 不用做。
            return None
        # 先标记，再释放。
        state.lora_released = True
        # 放到后台执行，不让当前请求等。
        task = asyncio.create_task(self.lora_registry.release(state.obj.lora_id))
        # 存起来，防止任务被回收。
        self._lora_release_tasks.add(task)
        # 完成后自动从集合里移除。
        task.add_done_callback(self._lora_release_tasks.discard)
        # 返回任务，调用者可以选择等它。
        return task

    # 【干什么】找到该请求的 ReqState，返回一个可以逐段取结果的异步生成器。
    # [坑] 这是普通函数，不是协程：调用时立刻取出 state。
    #      这样即使 handle_loop 稍后把 rid 从字典里删掉，手里的 state 依然有效。
    def _wait_one_response(
        self,
        # 原始请求。
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        # HTTP 请求对象，可能是 None。
        request: Optional[fastapi.Request] = None,
    ):
        # 按编号取出状态。
        # Batch dispatch builds every waiter before advancing any.
        # Both removers append the output after the del, so the ReqState stays valid.
        state = self.rid_to_state[obj.rid]
        # 已经取消，而且根本没发给调度器，调度器就不会有回音。
        if state.abort_sent and not state.dispatched:
            # 所以在这里自己造一个"已取消"的结果。
            # Skipped by _skip_dispatch_if_aborted. Finish it here, once the
            # waiter holds its state, as the scheduler finishes a queued abort.
            self._handle_abort_req(AbortReq(rid=obj.rid))
        # 返回异步生成器。注意它此时还没有开始执行，等上层来取时才会跑。
        return self._stream_one_response(obj=obj, state=state, request=request)

    # 【干什么】等铃响 → 取走结果 → 返回，直到请求结束。
    # 【何时被调用】请求发出之后，由 generate_request 驱动。
    # 【输入 / 输出】每次 yield 一个字典，里面有 text、output_ids、meta_info。
    #
    # [图]
    #   +--> wait state.event --timeout--> client gone? --yes--> abort, raise
    #   |          | set                        | no
    #   |          v                            +------> wait again
    #   |    take out_list, clear event
    #   |          |
    #   |    finished? --yes--> yield, stop
    #   |          | no
    #   +--- yield (only if stream)
    async def _stream_one_response(
        self,
        # 原始请求。
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        # 这个请求的"取件柜"。
        state: ReqState,
        # HTTP 请求对象，可能是 None。
        request: Optional[fastapi.Request] = None,
    ):
        # 用户要不要流式返回。向量请求没有这个字段，当作 False。
        # Not all request types have `stream` (e.g., EmbeddingReqInput). Default to non-streaming.
        is_stream = getattr(obj, "stream", False)
        # 下一次检查"用户是否断开"的时间。0 表示第一次就检查。
        # 0.0 polls on the first output, catching a client lost while queued.
        next_disconnect_poll = 0.0
        # 一直循环到请求结束。
        while True:
            # 第 1 段：等结果。
            # HTTP 请求要带超时地等：到时间醒一次，看看用户是否已断开。
            # 断开就取消，省下 GPU。
            try:
                # 直接用 Engine，没有网络连接，不存在断开。
                if request is None:
                    # 安心等铃响。等待时会让出执行权，别的请求可以继续处理。
                    # Engine requests have no HTTP client to poll for disconnects.
                    await state.event.wait()
                else:
                    # 有网络连接，带超时地等。
                    await asyncio.wait_for(
                        # 时间由环境变量 SGLANG_REQUEST_STATE_WAIT_TIMEOUT 决定。
                        state.event.wait(), timeout=_REQUEST_STATE_WAIT_TIMEOUT
                    )
            # 到时间了还没有结果，不算错误。
            except asyncio.TimeoutError:
                # 检查用户是否已经离开，三个条件：
                if (
                    # 有网络连接，
                    request is not None
                    # 不是后台任务（后台任务允许用户先离开），
                    and not obj.background
                    # 并且连接确实断了。
                    and await request.is_disconnected()
                ):
                    # 通知调度器取消，不再浪费 GPU。
                    # Abort the request for disconnected requests (non-streaming, waiting queue)
                    self.abort_request(obj.rid)
                    # 抛出异常，结束整个处理流程。
                    # Use exception to kill the whole call stack and asyncio task
                    raise ValueError(
                        f"Request is disconnected from the client side (type 1). Abort request {obj.rid=}"
                    )
                # 用户还在，回到开头继续等。
                continue

            # 第 2 段：一次取走所有积压的结果。
            # [并发] 从取走到 clear() 之间没有 await，handle_loop 插不进来，
            #        所以不会把刚到的新结果连同铃声一起清掉。
            # 拿走整个列表。
            # Drain all pending outputs atomically.
            out_list = state.out_list
            # 换上一个新的空列表，之后的结果放进这里。
            state.out_list = []
            # 记下此刻是否已经结束。
            finished = state.finished
            # 把铃复位，下次有新结果时才能再响。
            state.event.clear()

            # 第 3 段：积压了多条时怎么处理，取决于输出方式：
            #   增量（incremental）：每条只含新增部分，必须合并，丢一条就少一段
            #   累计（默认）        ：每条都含从头到现在的全部，取最后一条就够
            # 是否为增量输出。
            # With incremental streaming, each chunk is a delta — coalesce
            # multiple queued chunks to avoid dropping token ids.
            incremental_stream = is_stream and self.incremental_streaming_output
            # 增量输出，而且积压了不止一条，
            if incremental_stream and len(out_list) > 1:
                # 就合并成一条：文本和 token 拼起来，其余取最后一条的。
                out = self._coalesce_streaming_chunks(
                    # 积压的结果。
                    out_list,
                    # 编号，写日志用。
                    obj.rid,
                    # [略过] 自定义附加信息也要一起合并。
                    state.customized_info_accumulated.keys(),
                )
            else:
                # 其他情况，取最后一条，它包含了最完整的内容。
                out = out_list[-1]
                # [略过] 前面几条里可能带有自定义附加信息，丢掉它们时要把信息补回来：
                if (
                    # 流式请求，
                    is_stream
                    # 累计输出，
                    and not incremental_stream
                    # 而且确实有这种信息。
                    and state.customized_info_reported_keys
                ):
                    # 取出最后一条的附加信息。
                    meta_info = out.get("meta_info")
                    # 有才处理。
                    if meta_info is not None:
                        # 遍历累计的信息。
                        for key, values in state.customized_info_accumulated.items():
                            # 只补已经对外公布过的那些。
                            if key in state.customized_info_reported_keys:
                                # 最后一条里没有才补，不会覆盖。
                                meta_info.setdefault(key, list(values))

            # 累计输出时，文本是空着的，现在才拼。四个条件：
            # Resolve deferred text for non-incremental streaming.
            # _handle_batch_output sets "text": None on intermediate chunks
            # to avoid O(n) string rebuild per step (O(n^2) total).
            if (
                # 流式请求，
                is_stream
                # 累计输出，
                and not incremental_stream
                # 结果里有文本这一项，
                and "text" in out
                # 但内容是 None。
                and out["text"] is None
            ):
                # 拼出完整文本。好处是积压多条时，只需拼这一次。
                out["text"] = state.get_text()

            # [略过] beam search 的结果。
            # Flattened so the downstream finished/logging/metrics logic is shared.
            if out.get("beam_results"):
                # 还没结束，
                if not finished:
                    # 中间结果不返回，继续等。
                    # Intermediate beam output; skip until finished.
                    continue
                # 整理成与普通结果相同的样子，后面的代码可以共用。
                out = build_beam_search_out(out)

            # 第 4 段：请求结束。记日志、处理异常结束，返回最后一次结果。
            if finished:
                # 第一次给用户发内容，
                # Record response sent time right before we log finished results and metrics.
                if not state.time_stats.response_sent_to_client_time:
                    # 就记下这个时间。
                    state.time_stats.set_response_sent_to_client_time()
                    # 并写进返回结果。
                    out["meta_info"]["response_sent_to_client_ts"] = (
                        # 换算成真实的时间戳。
                        state.time_stats.get_response_sent_to_client_realtime()
                    )
                # 按设置写"请求完成"的日志。
                self.request_logger.log_finished_request(
                    obj,
                    out,
                    request=request,
                )

                # [略过] 需要导出每个请求的指标，
                if self.request_metrics_exporter_manager.exporter_enabled():
                    # 就另开一个任务去写，不耽误返回。
                    asyncio.create_task(
                        # 写入一条记录。
                        self.request_metrics_exporter_manager.write_record(obj, out)
                    )

                # 结束原因是字典，里面带有详细信息，可能是出错或被取消。
                # Check if this was an abort/error created by scheduler
                if isinstance(out["meta_info"].get("finish_reason"), dict):
                    # 检查是不是异常结束。非流式请求会在里面直接抛出错误。
                    abort_out = await self._handle_abort_finish_reason(
                        # 结果、状态、是否流式。
                        out, state, is_stream
                    )
                    # 流式请求没法再改 HTTP 状态码，所以把错误当作内容返回。
                    if abort_out is not None:
                        # 返回这条错误信息。
                        yield abort_out
                        # 结束。
                        break

                # 正常结束，返回最后一次结果。
                yield out
                # 跳出循环，这个协程就完成了。
                break

            # 第 5 段：还没结束。顺便查一下用户是否断开，但不必每个 token 都查。
            # 当前时间。
            # is_disconnected() costs an event-loop pass, so poll at most once per wait
            # timeout; StreamingResponse cancels a disconnected stream without polling.
            now = time.monotonic()
            # 该检查了吗？三个条件：
            if (
                # 有网络连接，
                request is not None
                # 不是后台任务，
                and not obj.background
                # 距离上次检查已经够久。
                and now >= next_disconnect_poll
            ):
                # 定好下一次检查的时间。
                next_disconnect_poll = now + _REQUEST_STATE_WAIT_TIMEOUT
                # 用户断开了，
                if await request.is_disconnected():
                    # 通知调度器取消。
                    # Abort the request for disconnected requests (running)
                    self.abort_request(obj.rid)
                    # 抛出异常，结束整个处理流程。
                    # Use exception to kill the whole call stack and asyncio task
                    raise ValueError(
                        f"Request is disconnected from the client side (type 3). Abort request {obj.rid=}"
                    )

            # 流式请求把这一段发出去，然后回到开头继续等；非流式则什么都不返回，继续等。
            if is_stream:
                # 第一次给用户发内容，
                # Record response sent time right before we send response.
                if not state.time_stats.response_sent_to_client_time:
                    # 就记下这个时间，用来算首 token 延迟。
                    state.time_stats.set_response_sent_to_client_time()
                    # 并写进返回结果。
                    out["meta_info"]["response_sent_to_client_ts"] = (
                        # 换算成真实的时间戳。
                        state.time_stats.get_response_sent_to_client_realtime()
                    )
                # 把这一段交给上层，由它发给用户。
                yield out

    # 【干什么】处理一批请求：分词、发送、收集结果。
    # 【何时被调用】generate_request 里，用户一次传入多条 prompt，或者 n > 1 时。
    # [图] parallel_sample_num == 1（普通的一批）
    #        ├─ 整批处理：一次分词，一条消息发出
    #        └─ 逐条处理：分一条、发一条
    #      parallel_sample_num > 1（每条 prompt 要 n 个不同答案）
    #        └─ 先算好 prompt 的 KV 缓存 → 复制 n 份 → 每份各自采样
    #      最后：流式就边收边返回，非流式就等全部完成
    # 怎么读：先看 n == 1 的部分，n > 1 可以第二遍再看。
    async def _handle_batch_request(
        self,
        # 整批请求。
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        # HTTP 请求对象，用来检查用户是否断开连接。
        request: Optional[fastapi.Request],
        # 本次调用创建的所有状态，出错时统一清理。
        request_states: Dict[str, ReqState],
    ):
        # 一共几条。
        batch_size = obj.batch_size

        # 每条请求一个异步生成器，用来等待结果。
        generators = []
        # 每条请求的编号，顺序和上面一致。
        rids = []
        # 每条 prompt 只要一个答案。
        if getattr(obj, "parallel_sample_num", 1) == 1:
            # 适合整批处理。
            if self._should_use_batch_tokenization(batch_size, obj):
                # 整批分词。
                tokenized_objs = await self._batch_tokenize_and_process(batch_size, obj)
                # 整批发送。
                await self._send_batch_request(tokenized_objs)

                # 为每条请求准备一个"等结果"的生成器。
                # Set up generators for each request in the batch
                for i in range(batch_size):
                    # 第 i 条。
                    tmp_obj = obj[i]
                    # 它的状态。
                    state = self.rid_to_state[tmp_obj.rid]
                    # 用户要求返回 prompt 的 token id。
                    if tmp_obj.return_prompt_token_ids:
                        # 存到状态里，返回结果时带上。
                        state.prompt_token_ids = list(tokenized_objs[i].input_ids)
                    # 创建生成器。此时还没开始等，下面统一处理。
                    generators.append(self._wait_one_response(tmp_obj, request))
                    # 记下编号。
                    rids.append(tmp_obj.rid)
            # 逐条处理。
            else:
                # [略过] 训练和推理共用显卡时，让调度器等这一批全部到齐再开始。
                # 默认什么也不做。
                # Sequential tokenization and processing
                with (
                    input_blocker_guard_region(
                        dispatch_to_scheduler=self._dispatch_to_scheduler,
                    )
                    if get_bool_env_var("SGLANG_ENABLE_COLOCATED_BATCH_GEN")
                    else nullcontext()
                ):
                    # 逐条处理。
                    for i in range(batch_size):
                        # 第 i 条。
                        tmp_obj = obj[i]
                        # 分词。
                        tokenized_obj = await self._tokenize_one_request(tmp_obj)
                        # 它的状态。
                        state = self.rid_to_state[tmp_obj.rid]
                        # 用户要求返回 prompt 的 token id。
                        if tmp_obj.return_prompt_token_ids:
                            # 存到状态里。
                            state.prompt_token_ids = list(tokenized_obj.input_ids)
                        # 分好一条就发一条，不用等其他的。这样第一条能尽早开始算。
                        await self._send_one_request(tokenized_obj)
                        # 创建"等结果"的生成器。
                        generators.append(self._wait_one_response(tmp_obj, request))
                        # 记下编号。
                        rids.append(tmp_obj.rid)
        # 每条 prompt 要多个不同的答案（n > 1）。
        else:
            # 批太大时打印警告。
            # FIXME: When using batch and parallel_sample_num together, the perf is not optimal.
            if batch_size > 128:
                logger.warning(
                    "Sending a single large batch with parallel sampling (n > 1) has not been well optimized. "
                    "The performance might be better if you just duplicate the requests n times or use "
                    "many threads to send them one by one with parallel sampling (n > 1)."
                )

            # 拆成一条条请求。
            # Tokenize all requests
            objs = [obj[i] for i in range(batch_size)]
            # 同时处理所有的分词，等全部完成。
            tokenized_objs = await asyncio.gather(
                *(self._tokenize_one_request(obj) for obj in objs)
            )

            # 第一步：预热。每条 prompt 先算一次，把 KV 缓存放进 radix tree，
            # 之后 n 份都能直接用，不必把同一个 prompt 算 n 遍。
            # Cache the common prefix for parallel sampling
            for i in range(batch_size):
                # 复制一份，专门用于预热。
                tmp_obj = copy.copy(objs[i])
                # 预热不占用 LoRA 的计数。
                # Warmup borrows the samples' LoRA references; only samples release
                # them. Keep LoRA on tokenized_obj for the correct prefix-cache key.
                tmp_obj.lora_path = None
                # 同上。
                tmp_obj.lora_id = None
                # 分词后的对象也复制一份。
                tokenized_obj = copy.copy(tokenized_objs[i])
                # [略过] 带图片。
                # Ensure independent mm_items so wrap_shm_features won't mutate the original
                if hasattr(tokenized_obj, "mm_inputs") and tokenized_obj.mm_inputs:
                    # [略过] 复制一层，避免改到原对象。
                    tokenized_obj.mm_inputs = copy.copy(tokenized_obj.mm_inputs)
                    # [略过] 每张图片的信息也复制。
                    tokenized_obj.mm_inputs.mm_items = [
                        copy.copy(item) for item in tokenized_obj.mm_inputs.mm_items
                    ]
                # 换一个新编号，不能和正式请求重复。
                tokenized_obj.rid = tmp_obj.regenerate_rid()
                # 采样参数复制一份，下面要改。
                tokenized_obj.sampling_params = copy.copy(tokenized_obj.sampling_params)
                # 不生成任何 token，只做 prefill。
                tokenized_obj.sampling_params.max_new_tokens = 0
                # 不需要流式。
                tokenized_obj.stream = False
                # 登记预热请求的状态。
                self._init_req_state(tmp_obj)
                # 也记到本次调用的状态表里，方便出错时清理。
                request_states[tmp_obj.rid] = self.rid_to_state[tmp_obj.rid]
                # 发送。
                await self._send_one_request(tokenized_obj)
                # 等它完成。必须等：缓存还没写好，后面的请求就用不上。
                await self._wait_one_response(tmp_obj, request).__anext__()

            # 存放原始请求的状态。
            # Retain initial states until all warmups succeed so errors can
            # release their LoRA references. Sampling requests take ownership below.
            initial_req_states = {}
            # rid 可能是列表，也可能是单个。
            for initial_rid in obj.rid if isinstance(obj.rid, list) else [obj.rid]:
                # 原始请求的状态。
                initial_state = request_states[initial_rid]
                # 登记表里仍然是它。
                if self.rid_to_state.get(initial_rid) is initial_state:
                    # 删掉：原始请求只是模板，真正执行的是下面复制出来的 n 份。
                    del self.rid_to_state[initial_rid]
                    # LoRA 改由那 n 份负责释放。
                    initial_state.lora_released = True
                    # 留着，后面还要记录完成时间。
                    initial_req_states[initial_rid] = initial_state

            # 第二步：每条 prompt 复制 n 份并发出去。
            # Expand requests, assign new rids for them, and send them
            for i in range(batch_size):
                # 第几个答案。
                for sample_index in range(obj.parallel_sample_num):
                    # 复制请求。
                    tmp_obj = copy.copy(objs[i])
                    # 复制分词结果。
                    tokenized_obj = copy.copy(tokenized_objs[i])
                    # 每一份的采样参数。如果设了随机种子，各份要用不同的种子，
                    # 否则答案会一样。
                    tokenized_obj.sampling_params = (
                        tokenized_obj.sampling_params.for_sample(sample_index)
                    )
                    # [略过] 带图片。
                    # Ensure independent mm_items so wrap_shm_features won't mutate the original
                    if hasattr(tokenized_obj, "mm_inputs") and tokenized_obj.mm_inputs:
                        # [略过] 复制一层，避免互相影响。
                        tokenized_obj.mm_inputs = copy.copy(tokenized_obj.mm_inputs)
                        # [略过] 每张图片的信息也复制。
                        tokenized_obj.mm_inputs.mm_items = [
                            copy.copy(item) for item in tokenized_obj.mm_inputs.mm_items
                        ]
                    # 每一份都有自己的编号。
                    tokenized_obj.rid = tmp_obj.regenerate_rid()
                    # 登记状态。
                    self._init_req_state(tmp_obj)
                    # 取出刚登记的状态。
                    state = self.rid_to_state[tmp_obj.rid]
                    # 记到本次调用的状态表里。
                    request_states[tmp_obj.rid] = state
                    # 使用自己的时间统计。
                    tokenized_obj.time_stats = state.time_stats
                    # 用户要求返回 prompt 的 token id。
                    if tmp_obj.return_prompt_token_ids:
                        # 存到状态里。
                        state.prompt_token_ids = list(tokenized_objs[i].input_ids)
                    # 发送。
                    await self._send_one_request(tokenized_obj)
                    # 创建"等结果"的生成器。
                    generators.append(self._wait_one_response(tmp_obj, request))
                    # 记下编号。
                    rids.append(tmp_obj.rid)

                # 这条原始请求的状态还在。
                if objs[i].rid in initial_req_states:
                    # 记下完成时间：它的 n 份都已经发出去了。
                    initial_req_states[objs[i].rid].time_stats.set_finished_time()

        # 是否流式。
        # Wait for all requests
        is_stream = hasattr(obj, "stream") and obj.stream
        # 非流式。
        if not is_stream:
            # 等所有请求都完成。
            outputs = await self._collect_batch_responses(generators)
            # 一次返回整个列表。
            yield outputs
        # 流式。
        else:
            # 哪条有新内容就先返回哪条。
            async for response in self._stream_batch_responses(generators, rids):
                # 交给上层。
                yield response

    # 【干什么】等一批请求全部完成，按原来的顺序返回结果。
    async def _collect_batch_responses(self, generators):
        # 每个生成器开一个任务，这样它们可以同时等待。
        tasks = [asyncio.create_task(gen.__anext__()) for gen in generators]
        try:
            # 等全部完成。gather 返回的顺序和传入的顺序相同。
            return await asyncio.gather(*tasks)
        # 不管成功还是失败，都要清理。
        finally:
            # 逐个检查。
            for task in tasks:
                # 还没完成，说明有别的请求出错了，或者用户断开了。
                if not task.done():
                    # 取消它。
                    task.cancel()
            # 等取消真正生效。return_exceptions=True：取消产生的异常不要再抛出来。
            await asyncio.gather(*tasks, return_exceptions=True)
            # 关闭所有生成器，让它们执行自己的清理代码。
            await asyncio.gather(
                *(gen.aclose() for gen in generators),
                return_exceptions=True,
            )

    # 【干什么】一批请求流式返回：哪条先有新内容，就先返回哪条。
    # [例] 两条请求，返回顺序可能是 0、1、1、0……，用 index 字段区分。
    async def _stream_batch_responses(self, generators, rids):
        # 编号 → 在批里是第几条。
        rid_to_index = {rid: i for i, rid in enumerate(rids)}
        # 任务 → 对应的生成器。每个生成器先开一个"取下一段"的任务。
        task_map = {asyncio.create_task(gen.__anext__()): gen for gen in generators}
        try:
            # 还有没结束的请求。
            while task_map:
                # 等待，只要有任意一个完成就醒来。
                done, _ = await asyncio.wait(
                    task_map.keys(), return_when=asyncio.FIRST_COMPLETED
                )

                # 处理所有已完成的任务。
                for task in done:
                    # 取出它对应的生成器，并从表里删掉这个任务。
                    gen = task_map.pop(task)
                    try:
                        # 拿到这一段内容。如果请求已结束，这里会抛出
                        # StopAsyncIteration。
                        result = task.result()
                        # 写上它是第几条，用户才能区分。
                        result["index"] = rid_to_index[result["meta_info"]["id"]]
                        # 交给用户。
                        yield result
                        # 再开一个任务，等这条请求的下一段。
                        new_task = asyncio.create_task(gen.__anext__())
                        # 放回表里。
                        task_map[new_task] = gen
                    # 这条请求结束了。
                    except StopAsyncIteration:
                        # 不再放回表里，表会慢慢变空。
                        pass
        # 正常结束、出错或用户断开，都会走到这里。
        finally:
            # 还没完成的任务。
            pending_tasks = list(task_map)
            # 逐个处理。
            for task in pending_tasks:
                # 取消。
                task.cancel()
            # 确实有取消的。
            if pending_tasks:
                # 等取消真正生效。
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            # 关闭所有生成器。
            await asyncio.gather(
                *(gen.aclose() for gen in generators),
                return_exceptions=True,
            )

    # 【干什么】取消一条请求，或者取消全部请求。
    # 【何时被调用】用户断开连接、主动调用取消接口、暂停引擎时。
    # [坑] 这里只是"通知调度器去取消"，请求此刻还没有结束。
    #      真正结束要等调度器回复，见 _handle_abort_req 和 handle_loop。
    def abort_request(self, rid: str = "", abort_all: bool = False):
        # [坑] 调度器按"编号以它开头"来匹配。空字符串能匹配所有请求，必须拦住。
        # Empty rid would startswith-match every request on the scheduler.
        if not abort_all and not rid:
            logger.warning("Ignore abort_request with empty rid and abort_all=False")
            # 忽略。
            return
        # 找到这条请求的状态。取消全部时不需要。
        state = None if abort_all else self.rid_to_state.get(rid)
        # 只取消一条。
        if not abort_all:
            # 找到了。
            if state is not None:
                # 已经发过取消通知。
                if state.abort_sent:
                    # 不重复发。
                    return
                # 标记为已发送。
                state.abort_sent = True
            # 没找到，并且只有一个 tokenizer 进程，说明请求已经结束。
            # 有多个进程时，它可能登记在别的进程里，所以仍要通知调度器。
            elif get_serving().tokenizer_worker_num == 1:
                # 不用做。
                return
        # 创建取消消息。
        req = AbortReq(rid=rid, abort_all=abort_all)
        try:
            # 发给调度器。
            self._dispatch_to_scheduler(req)
        # 发送失败。
        except BaseException:
            # 是单条请求。
            if state is not None:
                # 撤销标记，这样下次还可以再试。
                state.abort_sent = False
            # 继续抛出异常。
            raise
        # 取消全部。
        if abort_all:
            # 调度器只能取消它收到的请求；还在分词、没发出去的，要在这里标记。
            # The scheduler aborts only the requests it has received. Mark the
            # rest, except those a pause holds, so they are not dispatched.
            for pending in self.rid_to_state.values():
                # 没发出去，也不是因为暂停才等着的。
                if not pending.dispatched and not pending.waiting_at_pause_gate:
                    # 标记后，发送前的检查会发现并放弃它。
                    pending.abort_sent = True
        # 开了指标统计。
        if self.enable_metrics:
            # 取消次数加 1。
            # TODO: also use custom_labels from the request
            self.metrics_collector.observe_one_aborted_request(
                self.metrics_collector.labels
            )

    # 【干什么】暂停生成。
    # 【何时被调用】强化学习更新权重之前。
    # 三种方式：abort 取消所有请求；in_place 原地停住，保留 KV 缓存；
    #           retract 退回等待队列，释放 KV 缓存
    async def pause_generation(self, obj: PauseGenerationReqInput):
        # 有多个 tokenizer 进程。
        if self.tokenizer_ipc_name is not None:
            # 交给转发器，由它通知所有进程。
            # Send to router which will broadcast to all workers
            # (router also handles forwarding to scheduler for non-abort modes)
            await self._pause_continue_through_router(obj)
            # 取消方式。
            if obj.mode == "abort":
                # 等本进程的请求都结束。
                # Abort polling: only the originator checks its own lock state
                await self._abort_all_until_unlocked()
            # 完成。
            return

        # 拿到条件变量的锁，才能修改暂停状态。
        async with self.is_pause_cond:
            # 标记为暂停。新来的请求会在 generate_request 里等待。
            self.is_pause = True
            # 不是取消方式。
            if obj.mode != "abort":
                # 通知调度器停下来。
                await self._async_dispatch_to_scheduler(obj)
            # 取消方式。
            else:
                # 反复取消，直到没有请求。
                await self._abort_all_until_unlocked()

    # 【干什么】反复发送"取消全部"，直到所有请求都结束。
    async def _abort_all_until_unlocked(self):
        # 循环检查。
        # we are using the model_update_lock to check if there is still on-going requests.
        while True:
            # 取消全部。需要重复发：上次发出后，可能又有请求刚分完词。
            # TODO: maybe make it async instead of fire-and-forget
            self.abort_request(abort_all=True)
            # 每个请求都拿着读锁，所以"锁没有被占用"就等于"没有请求在执行"。
            is_locked = await self.model_update_lock.is_locked()
            # 没有请求了。
            if not is_locked:
                # 结束循环。
                break
            # 过 1 秒再检查。
            await asyncio.sleep(1.0)

    # 【干什么】恢复生成，和 pause_generation 对应。
    async def continue_generation(self, obj: ContinueGenerationReqInput):
        # 有多个 tokenizer 进程。
        if self.tokenizer_ipc_name is not None:
            # 交给转发器通知所有进程。
            await self._pause_continue_through_router(obj)
            # 完成。
            return

        # 拿到锁。
        async with self.is_pause_cond:
            # 取消暂停标记。
            self.is_pause = False
            # 先通知调度器恢复。
            await self._async_dispatch_to_scheduler(obj)
            # 再唤醒所有等待的请求。
            self.is_pause_cond.notify_all()

    # 【干什么】把暂停或继续的命令交给转发器，并等待确认。
    async def _pause_continue_through_router(
        # 暂停或继续的命令。
        self, obj: Union[PauseGenerationReqInput, ContinueGenerationReqInput]
    ):
        # 当前的事件循环。
        loop = asyncio.get_event_loop()
        # 创建一个 Future，用来等确认。
        self._pause_continue_future = loop.create_future()
        # 发出命令。
        self._dispatch_to_scheduler(obj)
        # 等到广播传回来，见 _apply_pause_continue_broadcast。
        await self._pause_continue_future

    # 【干什么】收到转发器广播的"暂停/继续"通知。
    def _handle_pause_continue_broadcast(self, obj: PauseContinueBroadcastReq):
        """Called from handle_loop when a broadcast arrives from the router."""
        # 当前的事件循环。
        loop = asyncio.get_event_loop()
        # 这里是普通函数，不能 await，所以另开一个任务去做。
        loop.create_task(self._apply_pause_continue_broadcast(obj))

    # 【干什么】真正修改暂停状态。
    async def _apply_pause_continue_broadcast(self, obj: PauseContinueBroadcastReq):
        """Apply pause/continue state under the condition lock."""
        # 拿到锁。
        async with self.is_pause_cond:
            # 是暂停。
            if obj.is_pause:
                # 标记为暂停。
                self.is_pause = True
            # 是继续。
            else:
                # 取消标记。
                self.is_pause = False
                # 唤醒等待的请求。
                self.is_pause_cond.notify_all()

        # 如果命令是本进程发起的，说明有人在等确认。
        # Resolve the pending future if this worker initiated the pause/continue
        if self._pause_continue_future and not self._pause_continue_future.done():
            # 告诉它：完成了。
            self._pause_continue_future.set_result(True)
            # 清空，下次再用新的。
            self._pause_continue_future = None

    # 【干什么】从磁盘加载新权重。
    # 流程：（可选）取消所有请求 → 等现有请求结束 → 通知调度器加载 → 等回复
    async def update_weights_from_disk(
        self,
        # 新权重的路径等参数。
        obj: UpdateWeightFromDiskReqInput,
        # HTTP 请求对象，这里没有用到。
        request: Optional[fastapi.Request] = None,
    ) -> Tuple[bool, str]:
        # 确保接收结果的后台任务已经在运行，否则等不到回复。
        self.auto_create_handle_loop()

        # 没指定格式。
        if obj.load_format is None:
            # 用现在生效的格式。
            obj.load_format = self.config_value("load_format")
        logger.info("Start update_weights. Load format=%s", obj.load_format)

        # 用户要求先取消所有请求。
        if obj.abort_all_requests:
            # 取消全部。
            self.abort_request(abort_all=True)

        # 拿到锁再读，避免读到一半时被修改。
        # Immediately update the weights if the engine is in paused state
        async with self.is_pause_cond:
            # 当前是否暂停。
            is_paused = self.is_pause

        # 没有暂停：拿写锁，会等所有请求结束。
        # 已经暂停：不能拿写锁。被暂停的请求还占着读锁，会永远等下去。
        lock_context = (
            self.model_update_lock.writer_lock if not is_paused else nullcontext()
        )
        # 进入锁的范围。
        async with lock_context:
            # 通知调度器加载，并等待结果。
            (
                success,
                message,
                num_paused_requests,
            ) = await self._wait_for_model_update_from_disk(obj)

        # 成功并且要清缓存，而且有图片处理器。
        if success and obj.flush_cache and self.mm_processor is not None:
            # 清掉图片预处理的缓存。
            self.mm_processor.clear_preprocess_cache()
        # 成功，并且给了权重版本号。
        if success and obj.weight_version is not None:
            # 更新版本号，之后的结果里会带上它。
            self._update_weight_version_if_provided(obj.weight_version)
            # 写进返回信息。
            message += f" Weight version updated to {obj.weight_version}."

        # 返回：是否成功、说明、被暂停的请求数。
        return success, message, num_paused_requests

    # 【干什么】记录启动之后的配置改动，并写明是谁改的。
    def record_config_updates(self, source: str, **fields) -> None:
        """Record a control-plane config change: a weight update, a parser
        resolved from the chat template, a HiCache mirror attach.

        These land in the config bags like every other post-publish change, so
        one log carries the provenance for the whole process.
        """
        # 写进全局配置，source 是改动的来源。
        get_context().override(source, **fields)

    # 【干什么】读取一个配置"现在生效的值"。
    def config_value(self, name: str):
        """The value in effect for one config field."""
        # 少数字段由本对象自己保存，例如模型路径。
        if name in _MANAGER_OWNED_FIELDS:
            # 从本对象读。
            return getattr(self, name)
        # 其余从全局配置读。
        return get_context().config_leaf(name)

    # 【干什么】为保存现场准备一份当前配置。失败时返回 None，不影响保存请求数据。
    def _dump_config_snapshot(self) -> Optional[Dict[str, Any]]:
        """The config in effect, or None when it cannot be serialized.

        A dump is worth having even when the config is not: request data is the
        part that cannot be reconstructed afterwards.
        """
        try:
            # 当前生效的配置，并遮住密钥。
            return redact_server_args_secrets(
                self.resolved_config_dict(self.server_args.resolved_dict())
            )
        # 出错了。
        except Exception as e:
            logger.error(f"Failed to snapshot the resolved config for the dump: {e!r}")
            # 没有配置也可以接受。
            return None

    # 【干什么】为保存现场准备一份启动参数。
    def _server_args_for_dump(self) -> Optional[Dict[str, Any]]:
        # Redact even with watermarking off: the Python API accepts a server
        # key without --enable-watermark. The request dump pickles this as is;
        # `write_crash_dump` redacts again on its own.
        try:
            # 启动参数，并遮住密钥。
            return redact_server_args_secrets(self.server_args.resolved_dict())
        # 出错了。
        except Exception as e:
            logger.error(f"Failed to snapshot server_args for the dump: {e!r}")
            # 返回 None。
            return None

    # 【干什么】启动参数 + 之后的改动 = 当前完整配置。
    def resolved_config_dict(self, base: Dict[str, Any]) -> Dict[str, Any]:
        """``base`` (a serialized ``ServerArgs``) with the control-plane changes on top."""
        # 先叠加全局配置里的改动。
        resolved = get_context().resolved_server_args_dict(base)
        # 再处理由本对象保存的字段。
        for name in _MANAGER_OWNED_FIELDS:
            # 用本对象的值覆盖。
            resolved[name] = getattr(self, name)
        # 返回。
        return resolved

    # 【干什么】换了权重之后，更新对外显示的模型信息。
    def _update_model_path_info(self, model_path: str, load_format: str):
        # 对外显示的模型名。
        # These two stay on the manager: the readback reads them from here,
        # and a bag write would not reach the other processes anyway.
        self.served_model_name = model_path
        # 模型路径。
        self.model_path = model_path
        # 加载格式也记录下来。
        self.record_config_updates("tokenizer.update_weights", load_format=load_format)

    # 【干什么】通知调度器从磁盘加载权重，等所有 DP 副本都回复。
    async def _wait_for_model_update_from_disk(
        # 更新请求。
        self, obj: UpdateWeightFromDiskReqInput
    ) -> Tuple[bool, str]:
        # 要等几份回复。
        expected_workers = self.elastic_worker_count
        # 记到字段里，收到回复的函数会用。
        self.model_update_expected_workers = expected_workers
        # 清空上次的回复。
        self.model_update_tmp = []
        # 创建 Future，用来等结果。
        self.model_update_result = asyncio.Future()
        # 发出命令。
        self._dispatch_to_scheduler(obj)
        # 只有一份副本。
        if expected_workers == 1:
            # 等它回复。
            result = await self.model_update_result
            # 成功了。
            if result.success:
                # 更新模型信息。
                self._update_model_path_info(obj.model_path, obj.load_format)
            # 返回结果。
            return result.success, result.message, result.num_paused_requests
        # 有多份副本。
        else:
            # 等全部回复，得到一个列表。
            result = await self.model_update_result

            # 全都成功才算成功。
            all_success = all([r.success for r in result])
            # 成功了。
            if all_success is True:
                # 更新模型信息。
                self._update_model_path_info(obj.model_path, obj.load_format)
            # 收集每份副本的说明。
            all_message = [r.message for r in result]
            # 用竖线连成一句。
            all_message = " | ".join(all_message)
            # 收集每份副本暂停的请求数。
            all_paused_requests = [r.num_paused_requests for r in result]
            # 返回结果。
            return all_success, all_message, all_paused_requests

    # 【干什么】运行中修改日志设置。只改填了的字段，没填的保持原样。
    def configure_logging(self, obj: ConfigureLoggingReq):
        # 请求日志的设置。
        self.request_logger.configure(
            log_requests=obj.log_requests,
            log_requests_level=obj.log_requests_level,
            log_requests_format=obj.log_requests_format,
        )
        # 改了保存请求的目录。
        if obj.dump_requests_folder is not None:
            # 更新。
            self.dump_requests_folder = obj.dump_requests_folder
        # 改了攒多少条写一次文件。
        if obj.dump_requests_threshold is not None:
            # 更新。
            self.dump_requests_threshold = obj.dump_requests_threshold
        # 改了不保存哪些字段。
        if obj.dump_requests_exclude_meta_keys is not None:
            # 更新，复制成新的列表。
            self.dump_requests_exclude_meta_keys = list(
                obj.dump_requests_exclude_meta_keys
            )
        # 改了保存现场的目录。
        if obj.crash_dump_folder is not None:
            # 更新。
            self.crash_dump_folder = obj.crash_dump_folder
        # 改了日志级别。
        if obj.log_level is not None:
            # 先改本进程的。写错了会在这里报错，就不会再发给别人。
            # setLevel() may raise exception if obj.log_level is illegal string.
            # Let the exception propagate to the caller.
            # Only legal requests will be sent to scheduler.
            logging.getLogger().setLevel(obj.log_level.upper())
            # 再通知调度器。
            self._dispatch_to_scheduler(obj)
        logging.info(f"Config logging: {obj=}")

    # 【干什么】让垃圾回收不再检查现有对象，减少停顿。
    async def freeze_gc(self):
        """Send a freeze_gc message to the scheduler first, then freeze locally."""
        # 垃圾回收的触发频率。
        gc_threshold = get_device().gc_threshold
        # 通知调度器也做，它会再转给 detokenizer。
        self._dispatch_to_scheduler(FreezeGCReq(gc_threshold=gc_threshold))
        # 本进程也做。
        freeze_gc("Tokenizer Manager", gc_threshold)
        # 没有返回值。
        return None

    # 【干什么】为流式响应准备一个收尾任务：响应结束后，取消还没做完的请求。
    def create_abort_task(self, obj: GenerateReqInput):
        # 要执行的函数。注意它和 self.abort_request 同名，但不是同一个。
        # Abort the request if the client is disconnected.
        async def abort_request():
            # 等 2 秒。正常结束的请求这时已经从登记表里删除了。
            await asyncio.sleep(2)
            # 统一成列表。
            rids = [obj.rid] if obj.is_single else obj.rid
            # 逐个检查。
            for rid in rids:
                # 还在登记表里，说明没有正常结束，很可能是用户断开了。
                if rid in self.rid_to_state:
                    # 取消它，不让 GPU 白算。
                    self.abort_request(rid)

        # FastAPI 提供的机制：响应发完之后自动执行。
        background_tasks = BackgroundTasks()
        # 加入任务。
        background_tasks.add_task(abort_request)
        # 交给 HTTP 响应对象。
        return background_tasks

    # 【干什么】启动唯一的后台协程 handle_loop。已启动过就直接返回。
    # [坑] 为什么不在 __init__ 里启动？协程必须属于某个事件循环，
    #      而事件循环要等 HTTP 服务或 Engine 跑起来才有，所以拖到第一个请求时。
    def auto_create_handle_loop(self):
        # 已经启动过了。
        if self.event_loop is not None:
            # 直接返回。
            return

        # 取得当前的事件循环，没有就新建一个。
        # Create and start the handle_loop task
        loop = get_or_create_event_loop()
        # 把任务存进集合。没有人引用的任务可能被 Python 提前回收。
        self.asyncio_tasks.add(
            # 外面包一层：出现异常时会打印出来，否则异步任务会悄悄失败。
            loop.create_task(print_exception_wrapper(self.handle_loop))
        )
        # 记下来，表示已经启动。
        self.event_loop = loop

        # Python 只允许在主线程里设置信号处理。
        # We only add signal handler when the tokenizer manager is in the main thread
        # due to the CPython limitation.
        if threading.current_thread() is threading.main_thread():
            # 创建信号处理对象。
            signal_handler = self.signal_handler_class(self)
            # 收到 SIGTERM：做标记，等手头的请求处理完再退出。
            loop.add_signal_handler(signal.SIGTERM, signal_handler.sigterm_handler)
            # 收到 SIGQUIT：说明有子进程崩溃了，要立即清理并退出。
            # Update the signal handler for the process. It overrides the sigquit handler in the launch phase.
            loop.add_signal_handler(
                # 对应的处理函数。
                signal.SIGQUIT, signal_handler.running_phase_sigquit_handler
            )

        # 再启动一个后台任务，
        self.asyncio_tasks.add(
            # 每隔几秒看看是否该退出了。
            loop.create_task(print_exception_wrapper(self.sigterm_watchdog))
        )

    # 【干什么】后台协程：不停地收结果，分发给各自的请求。
    # 【何时被调用】第一个请求到来时启动，整个进程只有一个，一直运行。
    # 【副作用】更新各请求的 ReqState，并唤醒等待它们的协程。
    #
    # [图]
    #   Detokenizer --BatchStrOutput--> handle_loop
    #                                        |-- _handle_batch_output
    #                                        |     rid A -> ReqState A -> wake
    #                                        |     rid B -> ReqState B -> wake
    #                                        `-- others -> _result_dispatcher
    #
    # [对照 nano-vllm] nano-vllm 的 generate() 在主循环里直接收集输出，没有这一层。
    async def handle_loop(self):
        """The event loop that handles requests"""
        # 永远循环。
        while True:
            # 看门狗用来发现"卡住了"。没有消息时干等是正常的，所以等待期间先让它停止计时。
            with self.soft_watchdog.disable():
                # 等一条消息。await 期间，其他请求的协程可以运行。
                recv_obj = await async_sock_recv(self.recv_from_detokenizer)
            # 生成结果走主路径；
            # 控制命令的回复（例如"缓存已清空"）交给对应的处理函数。
            # 判断消息类型。
            if isinstance(
                # 收到的消息。
                recv_obj,
                # 文本结果、向量结果、token 结果。
                (BatchStrOutput, BatchEmbeddingOutput, BatchTokenIDOutput),
            ):
                # 拆开，分给各个请求。
                await self._handle_batch_output(recv_obj)
            else:
                # 其他消息，按类型找对应的处理函数。
                self._result_dispatcher(recv_obj)
            # 记下最近一次收到消息的时间，健康检查会用它判断引擎是否还活着。
            self.last_receive_tstamp = real_time()
            # 告诉看门狗"我还活着"，重新计时。
            self.soft_watchdog.feed()

    # 【干什么】把一批结果拆开，按 rid 放进各自的 ReqState，再唤醒等待者。
    # 【何时被调用】handle_loop 每收到一批输出。
    # 【副作用】更新 ReqState；请求结束时从 rid_to_state 里删除。
    # 怎么读：函数很长，但每一行（每个请求）只做四件事：
    #          找 state → 拼 meta_info → 累加输出，生成 out_dict → 放进 out_list 并按铃
    async def _handle_batch_output(
        self,
        # 一批结果，三种类型之一。
        recv_obj: Union[
            # 文本结果，最常见。
            BatchStrOutput,
            # 向量结果。
            BatchEmbeddingOutput,
            # 只有 token 的结果。
            BatchTokenIDOutput,
        ],
    ):
        # 生成类的结果才有自定义附加信息。
        if isinstance(recv_obj, (BatchStrOutput, BatchTokenIDOutput)):
            # 还原打包过的内容。通常是 None。
            customized_info = unwrap_from_pickle(recv_obj.customized_info)
        else:
            # 向量结果没有。
            customized_info = None
        # 已经放好结果、但还没按铃的请求。
        pending_notify: dict[str, ReqState] = {}
        # 攒够多少个再一起按铃，默认 16。
        batch_notify_size = get_serving().batch_notify_size
        # [例] rids = ["A", "B"]：第 0 行归 A，第 1 行归 B，其他字段也按同样的行号取。
        # i 是行号，rid 是请求编号。
        for i, rid in enumerate(recv_obj.rids):
            # 第 1 步：按 rid 找主人。找不到说明请求已被清理（例如用户断开），忽略即可。
            state = self.rid_to_state.get(rid, None)
            # 没有找到主人。
            if state is None:
                # 健康检查用的假请求，会提前删除自己，这是正常的。
                # Known race: /health_generate pops its rid as soon as ANY message bumps last_receive_tstamp.
                if rid.startswith(HEALTH_CHECK_RID_PREFIX):
                    # 跳过。
                    continue
                logger.warning(
                    f"Received output for {rid=} but the state was deleted in TokenizerManager."
                )
                # 跳过这一行，继续处理下一个请求。
                continue

            # 取得统计信息；这次没带就用上一次的。
            request_stats = state.update_request_stats(recv_obj.request_stats, i)
            # 从来没有收到过统计信息，说明这是同名旧请求的迟到结果。
            if request_stats is None:
                # A late row of an aborted request whose rid was reused.
                logger.warning(f"Received output for {rid=} before its request stats.")
                # 跳过，不能算到新请求头上。
                continue

            # [略过] KV 缓存检查工具，默认是 None。
            if (hook := self.canary_info_hook) is not None and isinstance(
                # 只检查生成类的结果。
                recv_obj, (BatchStrOutput, BatchTokenIDOutput)
            ):
                # 把结果交给它核对。
                hook.on_batch_output(
                    # 请求的状态。
                    state=state,
                    # 整批结果。
                    recv_obj=recv_obj,
                    # 附加信息。
                    customized_info=customized_info,
                    # 行号。
                    index=i,
                )

            # 第 2 步：拼附加信息：token 数、结束原因、命中缓存多少等。
            # 返回结果里的 meta_info 就是它。
            # Build meta_info and return value
            meta_info = {
                # 请求编号。
                "id": rid,
                # 结束原因，没结束时是 None。
                "finish_reason": recv_obj.finished_reasons[i],
                # 输入有多少个 token。
                "prompt_tokens": request_stats.prompt_tokens,
                # 当前用的是哪个版本的权重。
                "weight_version": self.config_value("weight_version"),
                # 被撤回过几次：显存不够时，请求会被退回队列重新算。
                "num_retractions": request_stats.retraction_count,
            }

            # 开启了指标统计，
            if self.enable_metrics:
                # 加上调度器记录的各个时间点。
                meta_info.update(_scheduler_time_stats(request_stats).to_meta_info())

            # 用户要求返回 logprob。
            if getattr(state.obj, "return_logprob", False):
                # 累加并转换成返回格式。
                self.convert_logprob_style(
                    # 往这里面写。
                    meta_info,
                    # 累计的数据存在状态里。
                    state,
                    # 每个位置要前几名。
                    state.obj.top_logprobs_num,
                    # 用户指定的 token。
                    state.obj.token_ids_logprob,
                    # 要不要把 token 转成文字；没有分词器就转不了。
                    state.obj.return_text_in_logprobs and not self.skip_tokenizer_init,
                    # 整批结果。
                    recv_obj,
                    # 行号。
                    i,
                    # 是否已经结束。
                    finished=recv_obj.finished_reasons[i] is not None,
                )
            # [略过] 用户要求返回每一步的候选 token：
            if (
                # 是生成请求，
                isinstance(state.obj, GenerateReqInput)
                # 并且开启了该选项。
                and state.obj.return_sampling_mask
            ):
                # 取出整批的候选信息。
                output_sampling_mask = recv_obj.output_token_sampling_mask
                # 写进附加信息。
                _add_sampling_mask_to_meta_info(
                    # 往这里面写。
                    meta_info,
                    # 累计的数据存在状态里。
                    state,
                    # 取出这一行，没有就是 None。
                    None if output_sampling_mask is None else output_sampling_mask[i],
                    # 是否已经结束。
                    finished=recv_obj.finished_reasons[i] is not None,
                )

            # 向量请求没有下面这些输出统计。
            if not isinstance(recv_obj, BatchEmbeddingOutput):
                # 一次加入多项。
                meta_info.update(
                    {
                        # 其中用于思考的 token 数。
                        "reasoning_tokens": recv_obj.reasoning_tokens[i],
                        # 到目前为止总共生成了多少个 token。
                        "completion_tokens": recv_obj.completion_tokens[i],
                        # 有多少输入 token 命中了前缀缓存，不用重算。
                        "cached_tokens": request_stats.cached_tokens,
                    }
                )
                # [略过] 生成中途换过权重时，记录每一段用的是哪个版本：
                if (
                    # 整批里有这个信息，
                    recv_obj.weight_versions is not None
                    # 而且这一行也有。
                    and (spans := recv_obj.weight_versions[i]) is not None
                ):
                    # 写进附加信息。
                    add_weight_versions_to_meta_info(
                        # 往这里面写。
                        meta_info,
                        # 每一段的版本。
                        spans,
                        # 总共生成了多少个 token。
                        num_output_tokens=recv_obj.completion_tokens[i],
                    )
                # [略过] PD 分离时，prefill 端用的权重版本。
                if recv_obj.prefill_weight_versions and (
                    # 取出这一行。
                    prefill_spans := recv_obj.prefill_weight_versions[i]
                ):
                    # 转换格式后写入。
                    meta_info["prefill_weight_versions"] = weight_version_spans_to_json(
                        # 每一段的版本。
                        prefill_spans
                    )
                # 缓存命中的明细，例如来自显存还是内存。
                meta_info["cached_tokens_details"] = request_stats.cached_tokens_details
                # 有自定义附加信息，
                if customized_info is not None:
                    # 累加并写入。子类可以改写这个函数。
                    self.update_request_meta_info(
                        # 往这里面写。
                        meta_info,
                        # 请求的状态。
                        state,
                        # 整批的附加信息。
                        customized_info,
                        # 行号。
                        i,
                        # 结束原因。
                        recv_obj.finished_reasons[i],
                    )

                # 图像占了多少个 token，没有就不写。
                # Add multimodal prompt token counts only for requests that
                # actually consumed them, so plain-text meta_info stays unchanged.
                if request_stats.image_tokens:
                    # 写入。
                    meta_info["image_tokens"] = request_stats.image_tokens
                # 音频占了多少个 token。
                if request_stats.audio_tokens:
                    # 写入。
                    meta_info["audio_tokens"] = request_stats.audio_tokens
                # 视频占了多少个 token。
                if request_stats.video_tokens:
                    # 写入。
                    meta_info["video_tokens"] = request_stats.video_tokens

            # [略过] 用户要求返回模型内部的隐藏状态。
            if getattr(recv_obj, "output_hidden_states", None):
                # 取出这一行。
                hidden_states = recv_obj.output_hidden_states[i]
                # 有才写。
                if hidden_states is not None:
                    # 写入。
                    meta_info["hidden_states"] = hidden_states
            # [略过] 用户要求返回每个 token 走了哪些 MoE 专家。
            if getattr(recv_obj, "routed_experts", None):
                # 取出这一行。
                val = recv_obj.routed_experts[i]
                # 有才写。
                if val is not None:
                    # 还是张量，说明没有经过反分词进程，需要自己编码。
                    # BatchStrOutput is pre-encoded by the detokenizer;
                    # BatchTokenIDOutput (skip_tokenizer_init) bypasses it.
                    if isinstance(val, torch.Tensor):
                        # 转成 base64 文本，才能放进 JSON。
                        val = pybase64.b64encode(val.numpy().tobytes()).decode("utf-8")
                    # 写入。
                    meta_info["routed_experts"] = val
            # [略过] 稀疏注意力选中的位置，处理方式相同。
            if getattr(recv_obj, "indexer_topk", None):
                # 取出这一行。
                val = recv_obj.indexer_topk[i]
                # 有才写。
                if val is not None:
                    # 还是张量，
                    if isinstance(val, torch.Tensor):
                        # 就编码成文本。
                        val = pybase64.b64encode(val.numpy().tobytes()).decode("utf-8")
                    # 写入。
                    meta_info["indexer_topk"] = val
            # 开了 DP 时，
            if getattr(recv_obj, "dp_ranks", None):
                # 记录是哪一份副本处理的。
                meta_info["dp_rank"] = recv_obj.dp_ranks[i]

            # 第 3 步：累加输出，并决定要不要返回、返回什么。
            # 有结束原因，就说明结束了。
            state.finished = recv_obj.finished_reasons[i] is not None

            # [略过] beam search 的结果；普通请求得到 None。
            # Must run after meta_info is fully populated.
            beam_out_dict = try_build_beam_search_out_dict(recv_obj, i, meta_info)

            # 是 beam search，
            if beam_out_dict is not None:
                # 直接使用。
                out_dict = beam_out_dict
            # 普通文本生成看这个分支。收到的是新增部分，先并入累计结果，再按请求类型返回：
            #   流式 + 增量  → 只返回新增部分
            #   流式 + 累计  → 返回全部（文本先放 None，取的时候再拼，省开销）
            #   非流式       → 没结束就不返回（out_dict = None）
            elif isinstance(recv_obj, BatchStrOutput):
                # 是否流式。
                # Not all request types have `stream` (e.g., EmbeddingReqInput). Default to non-streaming.
                is_stream = getattr(state.obj, "stream", False)
                # 是否为增量输出。
                incremental = is_stream and self.incremental_streaming_output
                # 这次新增的文本。
                delta_text = recv_obj.output_strs[i]
                # 这次新增的 token，从压平的数组里切出自己那一段。
                delta_output_ids = list(row_output_ids(recv_obj, i))
                # 之前已经发给用户多少个 token。
                output_offset = state.last_output_offset
                # 新文本并入累计结果。
                state.append_text(delta_text)
                # 新 token 并入累计结果。
                # [状态] output_ids: [11, 12] → [11, 12, 13]
                state.output_ids.extend(delta_output_ids)

                # 流式请求，
                if is_stream:
                    # 而且是增量输出：
                    if incremental:
                        # 只返回新增的 token。
                        output_token_ids = delta_output_ids
                        # 附加信息也只留新增的部分，例如 logprob。
                        _slice_streaming_output_meta_info(
                            # 要裁剪的内容。
                            meta_info,
                            # 从哪里开始算新增。
                            output_offset,
                            # 自定义信息同样裁剪。
                            state.customized_info_accumulated.keys(),
                        )
                        # 更新"已经发到哪里"。
                        state.last_output_offset = len(state.output_ids)
                        # 组装返回结果。
                        out_dict = {
                            # 只有新增的文本。
                            "text": delta_text,
                            # 只有新增的 token。
                            "output_ids": output_token_ids,
                            # 附加信息。
                            "meta_info": meta_info,
                        }
                    # 累计输出，并且已经结束：
                    elif state.finished:
                        # 组装最终结果。
                        out_dict = {
                            # 完整文本。
                            "text": state.get_text(),
                            # 复制一份再给出去，免得用户改动影响内部数据。
                            "output_ids": state.output_ids.copy(),
                            # 附加信息。
                            "meta_info": meta_info,
                        }
                    else:
                        # 累计输出，还在生成中：
                        # Non-incremental intermediate: pass reference (no
                        # copy) and defer text to _wait_one_response to avoid
                        # O(n) per-step cost that compounds to O(n^2).
                        out_dict = {
                            # 文本先空着，等 _stream_one_response 取的时候再拼。
                            "text": None,
                            # 直接给引用，不复制，省时间。
                            # [坑] 这个列表之后还会变长，所以拿到后要马上用掉。
                            "output_ids": state.output_ids,
                            # 附加信息。
                            "meta_info": meta_info,
                        }
                # 非流式，并且已经结束：
                elif state.finished:
                    # 组装最终结果。
                    out_dict = {
                        # 完整文本。
                        "text": state.get_text(),
                        # 全部 token 的副本。
                        "output_ids": state.output_ids.copy(),
                        # 附加信息。
                        "meta_info": meta_info,
                    }
                else:
                    # 非流式，还没结束：什么都不返回。
                    out_dict = None
                # 用户要求返回 prompt 的 token id，
                if out_dict is not None and state.prompt_token_ids is not None:
                    # 就加上。
                    out_dict["prompt_token_ids"] = state.prompt_token_ids
            # 跳过分词器的模式：没有文本，其余与上面相同。
            elif isinstance(recv_obj, BatchTokenIDOutput):
                # 是否流式。
                is_stream = getattr(state.obj, "stream", False)
                # 是否为增量输出。
                incremental = is_stream and self.incremental_streaming_output
                # 这次新增的 token。
                delta_output_ids = list(row_output_ids(recv_obj, i))
                # 之前已经发给用户多少个。
                output_offset = state.last_output_offset
                # 并入累计结果。
                state.output_ids.extend(delta_output_ids)

                # 流式请求，
                if is_stream:
                    # 而且是增量输出：
                    if incremental:
                        # 只返回新增的 token。
                        output_token_ids = delta_output_ids
                        # 附加信息也只留新增的部分。
                        _slice_streaming_output_meta_info(
                            # 要裁剪的内容。
                            meta_info,
                            # 从哪里开始算新增。
                            output_offset,
                            # 自定义信息同样裁剪。
                            state.customized_info_accumulated.keys(),
                        )
                        # 更新"已经发到哪里"。
                        state.last_output_offset = len(state.output_ids)
                        # 组装返回结果，没有文本。
                        out_dict = {
                            # 新增的 token。
                            "output_ids": output_token_ids,
                            # 附加信息。
                            "meta_info": meta_info,
                        }
                    # 累计输出，已经结束：
                    elif state.finished:
                        # 组装最终结果。
                        out_dict = {
                            # 全部 token 的副本。
                            "output_ids": state.output_ids.copy(),
                            # 附加信息。
                            "meta_info": meta_info,
                        }
                    else:
                        # 累计输出，还在生成中：
                        out_dict = {
                            # 直接给引用。
                            "output_ids": state.output_ids,
                            # 附加信息。
                            "meta_info": meta_info,
                        }
                # 非流式，已经结束：
                elif state.finished:
                    # 组装最终结果。
                    out_dict = {
                        # 全部 token 的副本。
                        "output_ids": state.output_ids.copy(),
                        # 附加信息。
                        "meta_info": meta_info,
                    }
                else:
                    # 非流式，还没结束：什么都不返回。
                    out_dict = None
                # 用户要求返回 prompt 的 token id，
                if out_dict is not None and state.prompt_token_ids is not None:
                    # 就加上。
                    out_dict["prompt_token_ids"] = state.prompt_token_ids
            else:
                # [略过] 剩下的只可能是向量结果。
                assert isinstance(recv_obj, BatchEmbeddingOutput)
                # 取出这一行的向量。
                embedding = recv_obj.embeddings[i]
                # 如果还有张量形式的，
                if (
                    # 整批里有，
                    recv_obj.tensor_embeddings is not None
                    # 这一行也有，
                    and recv_obj.tensor_embeddings[i] is not None
                ):
                    # 就优先用张量形式。
                    embedding = recv_obj.tensor_embeddings[i]
                # 组装返回结果。
                out_dict = {
                    # 向量。
                    "embedding": embedding,
                    # 附加信息。
                    "meta_info": meta_info,
                }
                # 池化后的隐藏状态，用户要求时才有。
                # Unpack pooled hidden states (PHS).
                # See paired sender logic in output_streamer.py.
                #   Stacked:     len == 1 and N > 1 → unwrap the tensor
                #   Non-stacked: len == N → index directly
                pooled_hidden_states = recv_obj.pooled_hidden_states
                # 有才处理。
                if pooled_hidden_states is not None:
                    # 多个请求的数据叠成了一个张量，
                    if len(pooled_hidden_states) == 1 and len(recv_obj.rids) > 1:
                        # 先取出这个张量，之后按行取。
                        pooled_hidden_states = pooled_hidden_states[0]
                    # 这一行有内容，
                    if pooled_hidden_states[i] is not None:
                        # 就放进结果。
                        out_dict["pooled_hidden_state"] = pooled_hidden_states[i]

            # 先假设不是第一次输出。
            # Set first_token_time on the first output batch.
            # This is the single write point for first_token_time.
            first_output_time = None
            # 0.0 表示还没有记录过首 token 时间，也就是第一次输出。
            if state.time_stats.first_token_time == 0.0:
                # 现在的时间。
                first_output_time = time.perf_counter()
                # 记录首 token 时间。
                state.time_stats.set_first_token_time(
                    # 非流式请求的结果是攒着发的，所以用调度器记录的时间更准。
                    ts=self._get_scheduler_first_token_time(state, request_stats)
                    # 拿不到就用现在的时间。
                    or first_output_time
                )
                # 同时作为"上一个 token"的时间，用来算之后的间隔。
                state.time_stats.set_last_time(ts=first_output_time)

            # 请求结束，做收尾工作。
            if state.finished:
                # [略过] 链路追踪要记录的属性。
                span_attrs = (
                    # 从结果里提取。
                    self.convert_to_span_attrs(state, recv_obj, i, request_stats)
                    # 只有开了追踪才需要，
                    if state.time_stats.trace_ctx.tracing_enable
                    # 否则是 None。
                    else None
                )
                # 记录结束时间。
                # Reuse the first batch's arrival time: a streaming request that
                # finishes in its first output has no decode interval.
                state.time_stats.set_finished_time(
                    # 第一次输出就结束的，用同一个时间，表示没有 decode 阶段。
                    ts=first_output_time, span_attrs=span_attrs
                )
                # 从收到请求到结束，总共用了多久。
                meta_info["e2e_latency"] = state.time_stats.get_e2e_latency()

                # [略过] 用了投机解码，
                if get_spec().speculative_algorithm:
                    # 就算出草稿 token 的接受率。
                    self._calculate_spec_decoding_metrics(meta_info, recv_obj, i)
                # 开启了指标统计，
                if self.enable_metrics:
                    # 取得生成的 token 数。
                    completion_tokens = (
                        # 正常情况从结果里取，
                        recv_obj.completion_tokens[i]
                        # 向量请求没有输出 token，
                        if not isinstance(recv_obj, BatchEmbeddingOutput)
                        # 当作 0。
                        else 0
                    )
                    # 加入延迟、吞吐等指标。
                    meta_info.update(
                        # 由各个时间点换算得到。
                        state.time_stats.convert_to_output_meta_info(
                            # 调度器那边的时间点。
                            _scheduler_time_stats(request_stats),
                            # 生成了多少个 token。
                            completion_tokens,
                            # 被撤回过几次。
                            num_retractions=request_stats.retraction_count,
                        )
                    )

                # [状态] 请求结束，从字典中删除。
                #        等待的协程手里还握着 state，仍能取到最后的结果。
                # [坑] 之后同一个 rid 就可以被新请求使用了。
                del self.rid_to_state[rid]

                # 用了 LoRA 就归还占用，没用则什么也不做。
                self._release_lora_once(state)

            # 第 4 步：放进取件柜。先攒着不按铃，凑够 batch_notify_size 个（默认 16）
            # 再一起按，随后 sleep(0) 让出执行权，让被唤醒的协程有机会把结果发给用户。
            # None 表示这次没有东西要给用户。
            if out_dict is not None:
                # 放进"取件柜"。
                state.out_list.append(out_dict)
                # 记下来，稍后一起按铃。用字典是为了同一个请求不会重复。
                pending_notify[rid] = state

                # 攒够了，
                if len(pending_notify) >= batch_notify_size:
                    # 逐个，
                    for s in pending_notify.values():
                        # 按铃，唤醒等待的协程。
                        s.event.set()
                    # 清空，重新开始攒。
                    pending_notify = {}
                    # 让出一次执行权，被唤醒的协程才能运行。
                    await asyncio.sleep(0)

            # 开启了指标，并且这个请求允许统计，
            if self.enable_metrics and state.obj.log_metrics:
                # 就更新 Prometheus 指标。
                self.collect_metrics(state, recv_obj, i, request_stats)
            # [略过] 设置了转储目录，并且请求已经结束，
            if self.dump_requests_folder and state.finished and state.obj.log_metrics:
                # 就把请求和结果存进文件，供以后重放。
                self.dump_requests(state, out_dict)
            # [略过] 设置了崩溃转储目录，
            if self.crash_dump_folder and state.finished and state.obj.log_metrics:
                # 就暂存最近的请求，崩溃时写进文件。
                self.record_request_for_crash_dump(state, out_dict)

        # 最后不足一批的，也别忘了按铃。
        # handle_loop awaits next recv immediately
        for s in pending_notify.values():
            # 按铃。
            s.event.set()

    # 【干什么】非流式请求：从调度器取得"第一个 token 是什么时候算出来的"。
    # 主进程不知道这个时间，因为非流式的结果攒了一些才送回来。
    @staticmethod
    def _get_scheduler_first_token_time(
        # 请求的状态，以及调度器送来的统计。
        state: ReqState, request_stats: RequestOutputStats
    ) -> Optional[float]:
        # 流式请求。
        # Non-streaming outputs are batched; use the scheduler's first-token time.
        if getattr(state.obj, "stream", False):
            # 第一个 token 会马上送回，用本进程收到的时间即可。
            return None
        # 调度器记录的 prefill 完成时间。
        stamp = _scheduler_time_stats(request_stats).prefill_finished_time
        # 没有记录。
        if stamp is None:
            # 返回 None。
            return None
        # 从日常时间换算成本进程的计时时间，两者起点不同。
        ts = convert_realtime_to_time(stamp)
        # 检查合理性：应该在创建之后、现在之前。
        if state.time_stats.created_time < ts <= time.perf_counter():
            # 合理，使用它。
            return ts
        # 不合理（例如系统时间被调整过），不用。
        return None

    # 【干什么】把这次新到的附加信息接到历史数据后面。
    @staticmethod
    def _accumulate_request_meta_info(
        # 要返回的附加信息。
        meta_info: dict,
        # 请求的状态，历史数据存在里面。
        state: ReqState,
        # 字段名。
        key: str,
        # 这次新到的数据。
        values: list,
    ) -> None:
        # 取出历史数据，第一次时新建一个空列表。
        accumulated = state.customized_info_accumulated.setdefault(key, [])
        # 接上新的。
        accumulated.extend(values)
        # 写进返回结果。
        meta_info[key] = accumulated
        # 记下这个字段出现过。
        state.customized_info_reported_keys.add(key)

    # 【干什么】处理一条请求的所有自定义附加信息。
    def update_request_meta_info(
        self,
        # 要返回的附加信息。
        meta_info: dict,
        # 请求的状态。
        state: ReqState,
        # 整批的自定义信息：字段名 → 每条请求的数据。
        customized_info: dict,
        # 本请求在这一批里是第几条。
        index: int,
        # 结束原因。这里没有用到，留给子类。
        finish_reason: Optional[dict],
    ) -> None:
        """Accumulate metadata; subclasses may use finish_reason for terminal data."""
        # 逐个字段处理。
        for key, values in customized_info.items():
            # 累计。
            self._accumulate_request_meta_info(
                meta_info,
                state,
                key,
                # 只取属于本请求的那一份。
                values[index],
            )

    # 【干什么】把累计的概率数据整理成返回给用户的格式，放进 meta_info。
    # 分三部分：每个 token 自己的概率、每个位置前 k 名、用户指定的 token。
    # 三部分用同一个办法：只处理新增的，不重复处理旧的。
    # [例] 原始数据有 5 条，已经整理过 3 条 → 这次只整理后 2 条。
    # [状态] xxx_val / xxx_idx 是原始数字；去掉后缀的 xxx 是整理好的结果。
    def add_logprob_to_meta_info(
        self,
        # 要写入的返回信息。
        meta_info: dict,
        # 请求的状态。
        state: ReqState,
        # 每个位置返回前几名。
        top_logprobs_num: int,
        # 用户指定要看的 token。
        token_ids_logprob: List[int],
        # 是否把 token id 也转成文字。
        return_text_in_logprobs: bool,
        # 请求是否已结束。
        finished: bool,
    ):
        # 输入部分：原始数据比整理好的多，说明有新增。
        # 1. Handle regular logprobs
        if len(state.input_token_logprobs_val) > len(state.input_token_logprobs):
            # 只取新增的，整理后接上去。
            state.input_token_logprobs.extend(
                self.detokenize_logprob_tokens(
                    state.input_token_logprobs_val[len(state.input_token_logprobs) :],
                    state.input_token_logprobs_idx[len(state.input_token_logprobs) :],
                    return_text_in_logprobs,
                )
            )

        # 输出部分：同样处理。
        if len(state.output_token_logprobs_val) > len(state.output_token_logprobs):
            # 只取新增的，整理后接上去。
            state.output_token_logprobs.extend(
                self.detokenize_logprob_tokens(
                    state.output_token_logprobs_val[len(state.output_token_logprobs) :],
                    state.output_token_logprobs_idx[len(state.output_token_logprobs) :],
                    return_text_in_logprobs,
                )
            )

        # 写进返回信息：输入部分。
        meta_info["input_token_logprobs"] = state.input_token_logprobs
        # 写进返回信息：输出部分。
        meta_info["output_token_logprobs"] = state.output_token_logprobs
        # 写进返回信息：输出部分一共几条。
        meta_info["output_token_logprobs_length"] = len(state.output_token_logprobs)

        # 用户要前 k 名。
        # 2. Handle top logprobs
        if top_logprobs_num > 0:
            # 输入部分是否用压平格式。
            # Guarded by the caller's return_logprob check, so obj is a
            # GenerateReqInput here.
            use_flat = state.obj.return_flat_raw_top_logprobs
            # [略过] 调度器已经送来了压平好的数组。
            if use_flat and state.input_top_logprobs_scheduler_flat is not None:
                # [略过] 还没转换过。
                # The scheduler already assembled the flat arrays (sent once
                # at prefill completion); encode them directly.
                if state.input_top_logprobs_flat_fields is None:
                    # [略过] 取出三样数据：概率、token id、开头空了几行。
                    val_arr, idx_arr, null_prefix = (
                        state.input_top_logprobs_scheduler_flat
                    )
                    # [略过] 转换成返回字段，并存起来，下次不用再算。
                    state.input_top_logprobs_flat_fields = (
                        _build_flat_top_logprobs_fields_from_arrays(
                            "input",
                            val_arr,
                            idx_arr,
                            null_prefix,
                            return_b64=state.obj.return_flat_raw_top_logprobs_b64,
                        )
                    )
                # [略过] 写进返回信息。
                meta_info.update(state.input_top_logprobs_flat_fields)
            # [略过] 要压平格式，但需要自己来压。
            elif use_flat:
                # [略过] 数据有变化才重新压。
                # Flat replaces nested for the input side only.
                if state.input_top_logprobs_flat_num_rows != len(
                    state.input_top_logprobs_val
                ):
                    try:
                        # [略过] 压平。
                        state.input_top_logprobs_flat_fields = (
                            _build_flat_top_logprobs_fields(
                                "input",
                                state.input_top_logprobs_val,
                                state.input_top_logprobs_idx,
                                top_logprobs_num,
                                return_b64=state.obj.return_flat_raw_top_logprobs_b64,
                            )
                        )
                    # [略过] 各行长度不一样，没法压平。
                    except ValueError as e:
                        # [略过] 放弃，改用普通格式。不能抛异常，
                        #        否则会影响同一批的其他请求。
                        # A raise here would disrupt unrelated requests in the
                        # shared batch-output loop; degrade to nested instead.
                        state.input_top_logprobs_flat_fields = None
                        logger.error(
                            "Falling back to nested input top logprobs for rid=%s: %s",
                            meta_info.get("id"),
                            e,
                        )
                    # [略过] 记下已经处理到多少行。
                    state.input_top_logprobs_flat_num_rows = len(
                        state.input_top_logprobs_val
                    )
                # [略过] 压平成功。
                if state.input_top_logprobs_flat_fields is not None:
                    # [略过] 写进返回信息。
                    meta_info.update(state.input_top_logprobs_flat_fields)
                # [略过] 失败。
                else:
                    # [略过] 改用下面的普通格式。
                    use_flat = False
            # 普通的嵌套格式。
            if not use_flat:
                # 有新增。
                if len(state.input_top_logprobs_val) > len(state.input_top_logprobs):
                    # 只整理新增的，接上去。
                    state.input_top_logprobs.extend(
                        self.detokenize_top_logprobs_tokens(
                            state.input_top_logprobs_val[
                                len(state.input_top_logprobs) :
                            ],
                            state.input_top_logprobs_idx[
                                len(state.input_top_logprobs) :
                            ],
                            return_text_in_logprobs,
                        )
                    )
                # 写进返回信息。
                meta_info["input_top_logprobs"] = state.input_top_logprobs
            # 输出部分是否用压平格式。
            use_flat_output = state.obj.return_flat_raw_output_top_logprobs
            # [略过] 要压平，并且请求结束了，一次做完。
            # Built once on the finished response; streaming is rejected and
            # only that response reaches a non-streaming client.
            if use_flat_output and finished:
                try:
                    # [略过] 压平后写进返回信息。
                    meta_info.update(
                        _build_flat_top_logprobs_fields(
                            "output",
                            state.output_top_logprobs_val,
                            state.output_top_logprobs_idx,
                            top_logprobs_num,
                            return_b64=state.obj.return_flat_raw_top_logprobs_b64,
                        )
                    )
                # [略过] 没法压平。
                except ValueError as e:
                    # [略过] 改用普通格式。
                    use_flat_output = False
                    logger.error(
                        "Falling back to nested output top logprobs for rid=%s: %s",
                        meta_info.get("id"),
                        e,
                    )
            # 普通的嵌套格式。
            if not use_flat_output:
                # 有新增。
                if len(state.output_top_logprobs_val) > len(state.output_top_logprobs):
                    # 只整理新增的，接上去。
                    state.output_top_logprobs.extend(
                        self.detokenize_top_logprobs_tokens(
                            state.output_top_logprobs_val[
                                len(state.output_top_logprobs) :
                            ],
                            state.output_top_logprobs_idx[
                                len(state.output_top_logprobs) :
                            ],
                            return_text_in_logprobs,
                        )
                    )
                # 写进返回信息。
                meta_info["output_top_logprobs"] = state.output_top_logprobs

        # 用户指定了要看哪些 token。
        # 3. Handle token_ids_logprob
        if token_ids_logprob is not None:
            # 输入部分有新增。
            if len(state.input_token_ids_logprobs_val) > len(
                state.input_token_ids_logprobs
            ):
                # 只整理新增的，接上去。
                state.input_token_ids_logprobs.extend(
                    self.detokenize_top_logprobs_tokens(
                        state.input_token_ids_logprobs_val[
                            len(state.input_token_ids_logprobs) :
                        ],
                        state.input_token_ids_logprobs_idx[
                            len(state.input_token_ids_logprobs) :
                        ],
                        return_text_in_logprobs,
                    )
                )
            # 输出部分有新增。
            if len(state.output_token_ids_logprobs_val) > len(
                state.output_token_ids_logprobs
            ):
                # 只整理新增的，接上去。
                state.output_token_ids_logprobs.extend(
                    self.detokenize_top_logprobs_tokens(
                        state.output_token_ids_logprobs_val[
                            len(state.output_token_ids_logprobs) :
                        ],
                        state.output_token_ids_logprobs_idx[
                            len(state.output_token_ids_logprobs) :
                        ],
                        return_text_in_logprobs,
                    )
                )

            # 写进返回信息：输入部分。
            meta_info["input_token_ids_logprobs"] = state.input_token_ids_logprobs
            # 写进返回信息：输出部分。
            meta_info["output_token_ids_logprobs"] = state.output_token_ids_logprobs

    # 【干什么】从整批结果里取出本请求的概率数据，先累计，再整理成返回格式。
    # 【何时被调用】handle_loop 收到结果，并且用户要求返回概率时。
    # [图] recv_obj 的第 i 份 → 接到 state 的原始数据后面 → add_logprob_to_meta_info
    def convert_logprob_style(
        self,
        # 要写入的返回信息。
        meta_info: dict,
        # 请求的状态。
        state: ReqState,
        # 每个位置返回前几名。
        top_logprobs_num: int,
        # 用户指定要看的 token。
        token_ids_logprob: List[int],
        # 是否把 token id 也转成文字。
        return_text_in_logprobs: bool,
        # 整批结果。
        recv_obj: BatchStrOutput,
        # 本请求在这一批里是第几条。
        recv_obj_index: int,
        # 请求是否已结束。
        finished: bool,
    ):
        # 这次有输入部分的概率。通常只有第一次会有，因为 prompt 只算一次。
        if (
            recv_obj.input_token_logprobs_val is not None
            and len(recv_obj.input_token_logprobs_val) > 0
            and recv_obj.input_token_logprobs_val[recv_obj_index] is not None
        ):
            # 接上概率值。
            state.input_token_logprobs_val.extend(
                recv_obj.input_token_logprobs_val[recv_obj_index]
            )
            # 接上 token id。
            state.input_token_logprobs_idx.extend(
                recv_obj.input_token_logprobs_idx[recv_obj_index]
            )
        # 这次有输出部分的概率。
        if (
            recv_obj.output_token_logprobs_val is not None
            and recv_obj.output_token_logprobs_val[recv_obj_index] is not None
        ):
            # 接上概率值。
            state.output_token_logprobs_val.extend(
                recv_obj.output_token_logprobs_val[recv_obj_index]
            )
            # 接上 token id。
            state.output_token_logprobs_idx.extend(
                recv_obj.output_token_logprobs_idx[recv_obj_index]
            )

        # 用户要前 k 名。
        if top_logprobs_num > 0:
            # 输入部分有数据。
            if (
                recv_obj.input_top_logprobs_val is not None
                and len(recv_obj.input_top_logprobs_val) > 0
            ):
                # 接上概率值。
                state.input_top_logprobs_val.extend(
                    recv_obj.input_top_logprobs_val[recv_obj_index]
                )
                # 接上 token id。
                state.input_top_logprobs_idx.extend(
                    recv_obj.input_top_logprobs_idx[recv_obj_index]
                )
            # [略过] 调度器送来的是压平好的数组。
            if (
                recv_obj.input_top_logprobs_val_flat is not None
                and recv_obj.input_top_logprobs_val_flat[recv_obj_index] is not None
            ):
                # [略过] 直接保存三样数据，不用累计。
                state.input_top_logprobs_scheduler_flat = (
                    recv_obj.input_top_logprobs_val_flat[recv_obj_index],
                    recv_obj.input_top_logprobs_idx_flat[recv_obj_index],
                    recv_obj.input_top_logprobs_flat_null_prefix[recv_obj_index],
                )
            # 输出部分有数据。
            if recv_obj.output_top_logprobs_val is not None:
                # 接上概率值。
                state.output_top_logprobs_val.extend(
                    recv_obj.output_top_logprobs_val[recv_obj_index]
                )
                # 接上 token id。
                state.output_top_logprobs_idx.extend(
                    recv_obj.output_top_logprobs_idx[recv_obj_index]
                )

        # 用户指定了要看哪些 token。
        if token_ids_logprob is not None:
            # 输入部分有数据。
            if (
                recv_obj.input_token_ids_logprobs_val is not None
                and len(recv_obj.input_token_ids_logprobs_val) > 0
            ):
                # 接上概率值。
                state.input_token_ids_logprobs_val.extend(
                    recv_obj.input_token_ids_logprobs_val[recv_obj_index]
                )
                # 接上 token id。
                state.input_token_ids_logprobs_idx.extend(
                    recv_obj.input_token_ids_logprobs_idx[recv_obj_index]
                )
            # 输出部分有数据。
            if recv_obj.output_token_ids_logprobs_val is not None:
                # 接上概率值。
                state.output_token_ids_logprobs_val.extend(
                    recv_obj.output_token_ids_logprobs_val[recv_obj_index]
                )
                # 接上 token id。
                state.output_token_ids_logprobs_idx.extend(
                    recv_obj.output_token_ids_logprobs_idx[recv_obj_index]
                )

        # 数据已经累计好，整理成返回格式。
        self.add_logprob_to_meta_info(
            meta_info,
            state,
            state.obj.top_logprobs_num,
            state.obj.token_ids_logprob,
            return_text_in_logprobs,
            finished=finished,
        )

    # 【干什么】把概率和 token id 配成一组，需要时再加上文字。
    # [例] [-0.1], [108386] → [(-0.1, 108386, "你好")]
    def detokenize_logprob_tokens(
        self,
        # 概率值。
        token_logprobs_val: List[float],
        # token id。
        token_logprobs_idx: List[int],
        # 是否需要文字。
        decode_to_text: bool,
    ):
        # 不需要文字。
        if not decode_to_text:
            # 第三项留空，保持格式一致。
            return [
                (logprob, token_id, None)
                for logprob, token_id in zip(token_logprobs_val, token_logprobs_idx)
            ]
        # 需要文字。
        else:
            # 必须有分词器。
            assert self.tokenizer is not None
            # [坑] 每个 id 要单独包成一个列表，否则新版 transformers 会把它们连成一整
            #      句。
            # In transformers v5, batch_decode([1, 2, 3]) concatenates all tokens
            # into one string. Wrap each ID in its own list so they decode separately.
            token_texts = self.tokenizer.batch_decode(
                [[idx] for idx in token_logprobs_idx]
            )
            # 三个列表按位置配成一组。
            return list(zip(token_logprobs_val, token_logprobs_idx, token_texts))

    # 【干什么】同上，但每个位置有多个候选 token。
    def detokenize_top_logprobs_tokens(
        self,
        # [形状] [位置数, k]，概率值。
        token_logprobs_val: List[float],
        # [形状] [位置数, k]，token id。
        token_logprobs_idx: List[int],
        # 是否需要文字。
        decode_to_text: bool,
    ):
        # 存放结果。
        # TODO: The current implementation only batches the detokenization for top-k tokens per single position.
        # We should batch all top-k tokens in all positions.
        ret = []
        # 逐个位置处理。
        for i in range(len(token_logprobs_val)):
            # 这个位置有数据。
            if token_logprobs_val[i]:
                # 整理这个位置的 k 个候选。
                ret.append(
                    self.detokenize_logprob_tokens(
                        token_logprobs_val[i], token_logprobs_idx[i], decode_to_text
                    )
                )
            # 没有数据（例如第一个 token，前面没有内容）。
            else:
                # 用 None 占位，保证位置不错开。
                ret.append(None)
        # 返回。
        return ret

    # [略过] 【干什么】计算投机解码的统计，例如草稿 token 有多少被接受。阶段 14 细讲。
    def _calculate_spec_decoding_metrics(
        self,
        # 要写入的返回信息。
        meta_info: Dict[str, Any],
        # 整批结果。
        recv_obj: Union[
            BatchStrOutput,
            BatchEmbeddingOutput,
            BatchTokenIDOutput,
        ],
        # 本请求是第几条。
        i: int,
    ) -> None:
        """Calculate speculative decoding metrics, such as acceptance rate and acceptance length metrics."""
        # 没有用投机解码，或者没有数据。
        if not (
            hasattr(recv_obj, "spec_verify_ct")
            and recv_obj.spec_verify_ct[i] > 0
            and hasattr(recv_obj, "spec_num_correct_drafts")
            and len(recv_obj.spec_num_correct_drafts) > i
        ):
            # 不用做。
            return

        # 小工具：取出某个字段里属于本请求的那一项。
        def row(name: str) -> Any:
            # 取出整列。
            values = getattr(recv_obj, name, None)
            # 有数据就取第 i 项，没有就是 None。
            return values[i] if values is not None and len(values) > i else None

        # 计算并写进返回信息。
        populate_spec_info(
            meta_info,
            num_draft_tokens=get_spec().speculative_num_draft_tokens,
            completion_tokens=recv_obj.completion_tokens[i],
            verify_ct=recv_obj.spec_verify_ct[i],
            num_correct_drafts=recv_obj.spec_num_correct_drafts[i],
            num_cap_tokens=row("spec_num_cap_tokens"),
            num_block_accept_tokens=row("spec_num_block_accept_tokens"),
            correct_drafts_histogram=row("spec_correct_drafts_histogram"),
            cap_lens_histogram=row("spec_cap_lens_histogram"),
        )

    # 【干什么】请求有没有要求按格式输出（JSON、正则等）。
    def _request_has_grammar(self, obj: GenerateReqInput) -> bool:
        # 四种写法，填了任意一种就算。
        return (
            obj.sampling_params.get("json_schema", None)
            or obj.sampling_params.get("regex", None)
            or obj.sampling_params.get("ebnf", None)
            or obj.sampling_params.get("structural_tag", None)
        )

    # 【干什么】收到一条结果后，更新性能指标。
    # 三个关键指标：
    #   TTFT：发出请求 → 看到第一个 token
    #   ITL ：相邻两个 token 之间的间隔
    #   E2E ：整条请求的总耗时
    def collect_metrics(
        self,
        # 请求的状态。
        state: ReqState,
        # 整批结果。
        recv_obj: BatchStrOutput,
        # 本请求是第几条。
        i: int,
        # 本请求的统计。
        request_stats: RequestOutputStats,
    ):
        # 到目前为止生成了多少个 token。
        completion_tokens = (
            recv_obj.completion_tokens[i]
            if getattr(recv_obj, "completion_tokens", None)
            else 0
        )

        # 用户自定义的指标标签。
        custom_labels = getattr(state.obj, "custom_labels", None)
        # 复制一份基础标签，例如模型名。
        labels = dict(self.metrics_collector.labels)
        # 有自定义标签。
        if custom_labels:
            # 合并进来。
            labels.update(custom_labels)
        # 开了优先级调度。
        if self.enable_priority_scheduling:
            # 请求的优先级。
            priority = getattr(state.obj, "priority", None)
            # 有优先级。
            if priority is not None:
                # 也作为标签，这样可以分别看各个优先级的延迟。
                labels["priority"] = str(priority)
        # 结束类型，没结束时是 None。
        finish_type = (recv_obj.finished_reasons[i] or {}).get("type")
        # 还没记录过 TTFT，说明这是第一次收到结果。
        if not state.ttft_observed:
            # 不是被中止的，也不是 PD 分离的 prefill 端（它不负责返回给用户）。
            # PD prefill workers never observe TTFT, so they never reach ITL.
            if (
                finish_type != "abort"
                and self.disaggregation_mode != DisaggregationMode.PREFILL
            ):
                # 标记为已记录。
                state.ttft_observed = True
                # 记下现在的 token 数，下次算差值。
                state.last_completion_tokens = completion_tokens
                # 记录 TTFT。
                self.metrics_collector.observe_time_to_first_token(
                    labels,
                    state.time_stats.get_first_token_latency(),
                    stream=getattr(state.obj, "stream", False),
                )
        # 不是第一次。
        else:
            # 这次新增了几个 token。
            num_new_tokens = completion_tokens - state.last_completion_tokens
            # 记录间隔。一次来了多个 token 时，收集器会按个数平均。
            self.metrics_collector.observe_inter_token_latency(
                labels,
                state.time_stats.get_interval(),
                num_new_tokens,
            )
            # 确实有变化。
            if num_new_tokens != 0:
                # 更新"上次收到的时间"。
                # On a decrease the collector drops the negative delta; restart
                # the baseline from the new count.
                state.time_stats.set_last_time()
                # 更新"上次的 token 数"。
                state.last_completion_tokens = completion_tokens

        # 请求结束了。
        if state.finished:
            # [略过] 投机解码验证了多少次，没用就是 0。
            spec_verify_ct = (
                recv_obj.spec_verify_ct[i]
                if hasattr(recv_obj, "spec_verify_ct")
                and recv_obj.spec_verify_ct
                and len(recv_obj.spec_verify_ct) > i
                else 0
            )

            # 结束原因。
            # Aborts have a truncated decode period; PD prefill workers have none.
            finish_reason = recv_obj.finished_reasons[i] or {}
            # 平均每个输出 token 的时间。被中止的请求不完整，不计算。
            time_per_output_token = (
                state.time_stats.get_time_per_output_token(completion_tokens)
                if self.disaggregation_mode != DisaggregationMode.PREFILL
                and finish_reason.get("type") in ("stop", "length")
                else None
            )

            # 记录整条请求的各项数据。
            self.metrics_collector.observe_one_finished_request(
                labels,
                request_stats.prompt_tokens,
                completion_tokens,
                request_stats.cached_tokens,
                state.time_stats.get_e2e_latency(),
                self._request_has_grammar(state.obj),
                request_stats.cached_tokens_details,
                spec_verify_ct=spec_verify_ct,
                is_streaming=getattr(state.obj, "stream", False),
                time_per_output_token=time_per_output_token,
            )

    # 【干什么】保存已完成的请求，攒够一批就写到文件。用来以后重现问题。
    def dump_requests(self, state: ReqState, out_dict: dict):
        # 设置了不保存的字段，并且有附加信息。
        if self.dump_requests_exclude_meta_keys and isinstance(
            out_dict.get("meta_info"), dict
        ):
            # 不保存的字段名。
            exclude = self.dump_requests_exclude_meta_keys
            # 确实包含这些字段。
            if any(k in out_dict["meta_info"] for k in exclude):
                # 去掉它们。
                filtered_meta = {
                    k: v for k, v in out_dict["meta_info"].items() if k not in exclude
                }
                # 生成新的字典。不能改原来的，它还要返回给用户。
                out_dict = {**out_dict, "meta_info": filtered_meta}

        # 加入等待列表：请求、结果、开始时间、结束时间。
        self.dump_request_list.append(
            (
                state.obj,
                out_dict,
                convert_time_to_realtime(state.time_stats.created_time),
                convert_time_to_realtime(state.time_stats.finished_time),
            )
        )

        # 攒够了。
        if len(self.dump_request_list) >= self.dump_requests_threshold:
            # 文件名用当前时间。
            filename = os.path.join(
                self.dump_requests_folder,
                datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".pkl",
            )
            # 写到文件。
            self._dump_data_to_file(
                data_list=self.dump_request_list,
                filename=filename,
                log_message=f"Dump {len(self.dump_request_list)} requests to {filename}",
            )
            # 换一个新的空列表。
            self.dump_request_list = []

    # 【干什么】记住最近 5 分钟完成的请求，崩溃时一起保存。
    def record_request_for_crash_dump(self, state: ReqState, out_dict: dict):
        # 现在的时间。
        current_time = real_time()
        # 要保存的内容。
        record = (
            state.obj,
            out_dict,
            convert_time_to_realtime(state.time_stats.created_time),
            current_time,
        )
        # Keep the record pickled: bytes are not tracked by the cyclic GC. As live
        # objects, five minutes of finished requests under load are a large number
        # of tracked objects, and every gen2 collection walks them all, stalling
        # this event loop for the whole walk.
        try:
            # 马上转成字节。对象太多会拖慢垃圾回收，而一段字节只算一个对象。
            blob = pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL)
        # 有内容不能转换。
        except Exception as e:
            # 只提醒一次。
            # The crash dump pickles the same tuple, so it could not hold this one.
            print_warning_once(
                "Leaving a finished request out of the crash dump history: "
                f"it does not pickle ({type(e).__name__})."
            )
            # 放弃这一条。
            return
        # 加到队列末尾。
        self.crash_dump_request_list.append((current_time, blob))
        # 队列最前面的是最旧的，超过 300 秒就删。
        # Remove requests older than 5 minutes based on finish time
        while (
            self.crash_dump_request_list
            and current_time - self.crash_dump_request_list[0][0] >= 300
        ):
            # 从前面删掉。
            self.crash_dump_request_list.popleft()

    # 【干什么】在后台把请求数据写到文件。
    def _dump_data_to_file(
        # 数据、文件名、日志内容。
        self, data_list: List[Tuple], filename: str, log_message: str
    ):
        logger.info(log_message)
        # 把请求、启动参数和当前配置合在一起。
        data = build_request_dump(
            data_list.copy(),
            self._server_args_for_dump(),
            self._dump_config_snapshot(),
        )
        # 写文件很慢，放到另一个线程，不能卡住事件循环。
        asyncio.create_task(asyncio.to_thread(save_request_dump, filename, data))

    # 【干什么】崩溃之前保存现场，方便事后查原因。
    # 内容：最近完成的请求、没完成的请求；可选：调度器的调用栈、显卡现场
    def dump_requests_before_crash(
        # 机器名，用来区分文件来自哪台机器。
        self, hostname: str = os.getenv("HOSTNAME", socket.gethostname())
    ):
        # 是否保存 Python 调用栈。
        should_dump_pyspy = envs.SGLANG_PYSPY_DUMP_BEFORE_CRASH.get()
        # 是否保存显卡现场。
        should_dump_cuda_coredump = envs.SGLANG_CUDA_COREDUMP_BEFORE_CRASH.get()
        # 两者有一个就算需要。
        should_dump_diagnostics = should_dump_pyspy or should_dump_cuda_coredump
        # 什么都不用保存。
        if not self.crash_dump_folder and not should_dump_diagnostics:
            # 直接返回。
            return

        # 已经保存过。崩溃时可能从多个地方调用到这里。
        if self.crash_dump_performed:
            logger.info(
                "SIGTERM/SIGQUIT/Exception triggered, but crash dump already performed, skipping."
            )
            # 不重复做。
            return
        # 第一次。
        else:
            # 先标记。
            self.crash_dump_performed = True

        # 要保存请求数据。
        # Dump requests info
        if self.crash_dump_folder:
            logger.error(f"Dumping requests before crash. {self.crash_dump_folder=}")

            # 记下垃圾回收原来是否开启。
            # Add finished requests from crash_dump_request_list (kept pickled). GC is
            # paused while they are rebuilt: each record becomes several tracked
            # objects, and every full collection would walk all of them built so far.
            gc_enabled = gc.isenabled()
            # 暂时关闭：下面会一次创建大量对象，会反复触发它。
            gc.disable()
            try:
                # 把字节还原成对象。
                data_to_dump = [
                    pickle.loads(blob) for _, blob in self.crash_dump_request_list
                ]
            finally:
                # 原来是开的。
                if gc_enabled:
                    # 恢复。
                    gc.enable()

            # 存放没完成的请求。最可能引发崩溃的就在这里面。
            # Add unfinished requests from rid_to_state
            unfinished_requests = []
            # 遍历登记表。
            for rid, state in self.rid_to_state.items():
                # 还没结束。
                if not state.finished:
                    # 把现在当作结束时间。
                    state.time_stats.set_finished_time()
                    # 加入：请求、目前已有的输出、开始和结束时间。
                    unfinished_requests.append(
                        (
                            state.obj,
                            (
                                state.out_list[-1]
                                if state.out_list
                                else state.get_crash_dump_output()
                            ),
                            convert_time_to_realtime(state.time_stats.created_time),
                            convert_time_to_realtime(state.time_stats.finished_time),
                        )
                    )
            # 有没完成的。
            if unfinished_requests:
                # 和已完成的合在一起。
                data_to_dump.extend(unfinished_requests)

            # 有数据。
            if data_to_dump:
                # 写到文件。这里不用后台线程，因为进程马上要退出了。
                filename = write_crash_dump(
                    self.crash_dump_folder,
                    hostname,
                    data_to_dump,
                    server_args=self._server_args_for_dump(),
                    resolved_config=self._dump_config_snapshot(),
                    watermark_config=self.server_args.watermark_config,
                )
                logger.error(
                    f"Dumped {len(self.crash_dump_request_list)} finished and {len(unfinished_requests)} unfinished requests before crash to {filename}"
                )

        # 要保存诊断信息。
        # Dump pyspy and cuda coredump
        if should_dump_diagnostics:
            logger.info(
                "Sleeping 5 seconds before crash diagnostics to let GPU activity settle."
            )
            # 等 5 秒，让显卡停下来。
            time.sleep(5)

            # 找到还活着的调度器进程。
            scheduler_procs = collect_scheduler_processes()
            # 有。
            if scheduler_procs:
                # 要调用栈。
                if should_dump_pyspy:
                    # 用 py-spy 工具查看每个调度器停在哪一行。
                    pyspy_dump_schedulers(scheduler_only=True)

                # 要显卡现场。
                if should_dump_cuda_coredump:
                    # 让显卡驱动写出现场文件。
                    trigger_cuda_user_coredump(scheduler_only=True)
                    # 要等多少秒才能写完。
                    cuda_coredump_wait_secs = (
                        envs.SGLANG_CUDA_COREDUMP_BEFORE_CRASH_WAIT_SECS.get()
                    )
                    # 需要等。
                    if cuda_coredump_wait_secs > 0:
                        logger.info(
                            "Waiting %.1f seconds for CUDA coredumps before exiting.",
                            cuda_coredump_wait_secs,
                        )
                        # 等待。
                        time.sleep(cuda_coredump_wait_secs)
            # 调度器都已经退出，没什么可看的。
            else:
                logger.error(
                    "No live scheduler processes found; skipping py-spy and CUDA coredump."
                )

    # 【干什么】等退出信号，收到后先把手上的请求做完，再关闭所有进程。
    # 【谁启动它】auto_create_handle_loop，作为后台任务一直运行。
    # [图] 收到 SIGTERM → gracefully_exit = True
    #         → 等 rid_to_state 变空 → 通知调度器退出 → 最多等一段时间
    #         → 强制结束剩下的进程 → 退出
    async def sigterm_watchdog(self):
        # 还没收到退出信号。信号处理函数只改这个标记，真正的工作在这里做。
        while not self.gracefully_exit:
            # 每 5 秒看一次。
            await asyncio.sleep(5)

        # 等待现有的请求全部完成。
        # Drain requests
        while True:
            # 还剩几条。
            remain_num_req = len(self.rid_to_state)
            # 它们的编号。
            remaining_rids = list(self.rid_to_state.keys())

            # 引擎已经不健康，请求不可能完成，不用再等。
            if self.server_status == ServerStatus.UnHealthy:
                # if health check failed, we should exit immediately
                logger.error(
                    "Signal SIGTERM received while health check failed. Force exiting."
                )
                # 保存现场。
                self.dump_requests_before_crash()
                # 留给子类的强制退出处理。
                self.force_exit_handler()
                # 不再等待。
                break

            # 用户要求立刻退出。
            elif envs.SGLANG_FORCE_SHUTDOWN.get():
                # if force shutdown flag set, exit immediately
                logger.error(
                    "Signal SIGTERM received while force shutdown flag set. Force exiting."
                )
                # 留给子类的强制退出处理。
                self.force_exit_handler()
                # 不再等待。
                break

            logger.info(
                f"Gracefully exiting... Remaining number of requests {remain_num_req}. Remaining requests {remaining_rids=}."
            )
            # 还有请求。
            if remain_num_req > 0:
                # 5 秒后再看。
                await asyncio.sleep(5)
            # 都完成了。
            else:
                # 结束等待。
                break

        # 有监视子进程的线程。
        # Stop the watchdog: child exits are expected during shutdown, not crashes.
        if self._subprocess_watchdog is not None:
            # 先停掉它。接下来子进程会退出，这是正常的，不是崩溃。
            self._subprocess_watchdog.stop()
        # 通知调度器：释放资源并退出。
        # Ask schedulers to release resources in userspace and exit (see
        # ShutdownReq), then wait for them before hard-killing the rest.
        self._dispatch_to_scheduler(ShutdownReq())
        # 最多等到什么时候。
        deadline = time.monotonic() + _SCHEDULER_EXIT_TIMEOUT_SECS
        # 没到时间，并且还有调度器活着。
        while time.monotonic() < deadline and collect_scheduler_processes():
            # 稍等再看。time.sleep 会卡住事件循环，但此时请求已经处理完，影响不大。
            time.sleep(0.1)
        # 到时间还没退出的。
        stragglers = [proc.pid for proc in collect_scheduler_processes()]
        # 有的话打印警告。
        if stragglers:
            # SIGKILL here lands mid-release,
            # which is how GPU memory survives a shutdown. Name the pids.
            logger.warning(
                f"Schedulers still alive {_SCHEDULER_EXIT_TIMEOUT_SECS}s after "
                f"ShutdownReq, killing them before they released: {stragglers}"
            )
        # 强制结束所有子进程。
        kill_process_tree(os.getpid(), include_parent=False, wait_timeout=60)
        # HTTP 服务登记过"停止服务"的函数。
        if self._server_stop_hook is not None:
            # 当前任务，也就是本函数自己。
            # sys.exit() here raises SystemExit into the loop and kills it,
            # so the ASGI server never runs its lifespan shutdown.
            # The loop outlives this coroutine now, so drop our own tasks first;
            # a pending handle_loop would be reported as destroyed-while-pending.
            current = asyncio.current_task()
            # 逐个处理后台任务。
            for task in self.asyncio_tasks:
                # 不是自己。
                if task is not current:
                    # 取消它。
                    task.cancel()
            # 让 HTTP 服务按正常流程关闭。
            self._server_stop_hook()
            # 不能用 sys.exit()，它会直接打断事件循环，HTTP 服务来不及收尾。
            return
        # 没有 HTTP 服务（直接使用 Engine），退出进程。
        sys.exit(0)

    # 【干什么】留给子类：强制退出前可以做点自己的事。
    def force_exit_handler(self):
        """Put some custom force exit logic here."""
        # 默认什么也不做。
        pass

    # 【干什么】调度器回复"这条请求已被取消"，在这里让它结束。
    # 【何时被调用】请求在排队、还没有占用 KV 缓存时被取消。
    # 正在执行的请求被取消时，走普通的结果通道，不经过这里。
    def _handle_abort_req(self, recv_obj: AbortReq):
        # 是健康检查用的请求。
        if is_health_check_generate_req(recv_obj):
            # 忽略。
            return
        # 找到状态。
        # Two scheduler messages can race in handle_loop for the same rid: a
        # batch output that finishes it normally (deletes rid_to_state[rid])
        # and this abort echo. If the finish wins, the rid is already gone and
        # there is nothing left to abort. Common under mass client
        # disconnects, amplified by prefix / abort_all fan-out.
        state = self.rid_to_state.get(recv_obj.rid)
        # 找不到：它可能刚好正常结束了。这很常见，不是错误。
        if state is None:
            logger.info(
                "Abort request for rid=%s not found in rid_to_state; "
                "likely already finished/removed.",
                recv_obj.rid,
            )
            # 不用做。
            return
        # 标记为结束。
        state.finished = True
        # 记下结束时间。
        state.time_stats.set_finished_time()

        # 取消的原因。
        abort_message = recv_obj.abort_message or "Abort in waiting queue"
        # 默认的结束原因。
        finish_reason = {
            "type": "abort",
            "message": abort_message,
        }
        # 调度器给了更具体的原因。
        if recv_obj.finished_reason:
            # 用它。
            finish_reason = recv_obj.finished_reason
        # 组装附加信息。
        meta_info = {
            "id": recv_obj.rid,
            "finish_reason": finish_reason,
            "weight_version": self.config_value("weight_version"),
            "e2e_latency": state.time_stats.get_e2e_latency(),
        }
        # 是不是生成请求。
        is_generate = isinstance(state.obj, GenerateReqInput)
        # 是不是流式。
        is_stream = is_generate and state.obj.stream
        # [略过] 要求返回 MoE 专家选择，但数据已经没有了。为了不返回残缺的结果，
        #        输出整个清空。
        # The scheduler echoes an abort only for a request that holds no KV
        # (queued, retracted or mid-chunk), so the routed experts of the tokens
        # it produced are gone. A non-streaming reply then carries no output
        # tokens rather than tokens without routed-experts rows.
        drop_output = is_generate and not is_stream and state.obj.return_routed_experts
        # [略过] 有权重版本信息。
        if recv_obj.weight_versions is not None:
            # [略过] 写进附加信息。
            add_weight_versions_to_meta_info(
                meta_info,
                recv_obj.weight_versions,
                num_output_tokens=(0 if drop_output else len(state.output_ids)),
            )
        # [略过] PD 分离：prefill 端用的权重版本。
        if prefill_spans := recv_obj.prefill_weight_versions:
            # [略过] 写进附加信息。
            meta_info["prefill_weight_versions"] = weight_version_spans_to_json(
                prefill_spans
            )
        # 用户要概率。
        if getattr(state.obj, "return_logprob", False):
            # 把已经收到的部分整理好。
            self.add_logprob_to_meta_info(
                meta_info,
                state,
                state.obj.top_logprobs_num,
                state.obj.token_ids_logprob,
                state.obj.return_text_in_logprobs
                and not get_serving().skip_tokenizer_init,
                finished=True,
            )

        # 取消之前已经生成的 token。
        output_ids = state.output_ids
        # 取消之前已经生成的文本。
        text = state.get_text()
        # [略过] 需要清空输出。
        if drop_output:
            # [略过] 清空。
            output_ids, text = [], ""
            # [略过] 清空。
            meta_info["routed_experts"] = ""
            # [略过] 每个 token 一项的字段，
            for key in _INCREMENTAL_STREAMING_META_INFO_KEYS:
                # [略过] 存在的话，
                if key in meta_info:
                    # [略过] 也要清空，长度才能一致。
                    meta_info[key] = []
            # [略过] 有概率的条数。
            if "output_token_logprobs_length" in meta_info:
                # [略过] 改成 0。
                meta_info["output_token_logprobs_length"] = 0
            # [略过] 有压平格式的概率。
            if "output_top_logprobs_shape" in meta_info:
                # [略过] 换成空的。
                meta_info.update(
                    _build_flat_top_logprobs_fields(
                        "output",
                        [],
                        [],
                        state.obj.top_logprobs_num,
                        return_b64=state.obj.return_flat_raw_top_logprobs_b64,
                    )
                )
        # 输出了几个 token。
        meta_info["completion_tokens"] = len(output_ids)
        # 流式，并且每次只给新增内容。
        if is_stream and self.incremental_streaming_output:
            # 只给最后一个。
            output_ids = [output_ids[-1]] if len(output_ids) > 0 else []
        # 组装最终结果。
        out = {
            "text": text,
            "output_ids": output_ids,
            "meta_info": meta_info,
        }
        # 用户要求返回 prompt 的 token id。
        if state.prompt_token_ids is not None:
            # 带上。
            out["prompt_token_ids"] = state.prompt_token_ids
        # 从登记表删除。
        del self.rid_to_state[recv_obj.rid]

        # 释放对 LoRA 的占用。
        self._release_lora_once(state)

        # 放进结果列表。
        state.out_list.append(out)
        # 唤醒正在等待的协程，它会把结果返回给用户。
        state.event.set()

    # [略过] 【干什么】转告调度器：哪些 DP 副本可用。
    def update_active_ranks(self, ranks: ActiveRanksOutput):
        # 原样转发。
        self._dispatch_to_scheduler(ranks)

    # [略过] 【干什么】处理弹性扩容完成的通知。弹性扩容：运行中增加显卡。
    def forward_elastic_scale_update(self, msg: ElasticScaleUpdateReq):
        # 失败了。
        if not msg.success:
            # 不再等待扩容。
            self.elastic_pending_ep_size = None
            # 记下状态。
            self.elastic_scale_phase = "failed"
            # 记下错误。
            self.elastic_last_error = msg.error
            # 结束。
            return

        # 成功了，转告调度器。
        self._dispatch_to_scheduler(msg)
        # 更新副本数。
        self.elastic_worker_count = physical_ep_size_to_dp_size(
            msg.effective_ep_size, self.attn_replica_size
        )
        # 不再等待扩容。
        self.elastic_pending_ep_size = None
        # 状态改为"已扩容"。
        self.elastic_scale_phase = "serving_expanded"
        # 清空错误。
        self.elastic_last_error = None
        # 以后的控制命令要等更多的回复。
        self.update_control_communicator_fan_out(self.elastic_worker_count)

    # [略过] 【干什么】返回弹性扩容的当前状态。
    def get_elastic_ep_state(self):
        # 组装成字典。
        return {
            "is_scaling_elastic_ep": self.elastic_pending_ep_size is not None,
            "effective_ep_size": self.elastic_worker_count * self.attn_replica_size,
            "pending_ep_size": self.elastic_pending_ep_size,
            "scale_phase": self.elastic_scale_phase,
            "last_error": self.elastic_last_error,
        }

    # [略过] 【干什么】发起弹性扩容。
    async def scale_elastic_ep(
        # 目标大小。
        self, obj: ScaleElasticEPReqInput
    ) -> ScaleElasticEPReqOutput:
        """Send a scale request to every DP scheduler."""
        # 上一次还没完成。
        if self.elastic_pending_ep_size is not None:
            # 拒绝，并说明原因。
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    "A previous scale operation has not completed yet. Wait until "
                    "all pending ranks have joined before issuing another scale."
                ),
                old_ep_size=self.elastic_worker_count * self.attn_replica_size,
                new_ep_size=obj.new_ep_size,
                pending_ep_size=self.elastic_pending_ep_size,
                scale_phase=self.elastic_scale_phase,
            )
        # 确保能收到回复。
        self.auto_create_handle_loop()
        # 发给所有 DP 副本，等全部回复。
        responses: List[
            ScaleElasticEPReqOutput
        ] = await self.scale_elastic_ep_communicator(obj)
        # 逐个检查。
        for res in responses:
            # 有一个失败。
            if not res.success:
                # 记下状态。
                self.elastic_scale_phase = res.scale_phase
                # 记下目标大小。
                self.elastic_pending_ep_size = res.pending_ep_size
                # 记下错误。
                self.elastic_last_error = res.message
                # 返回失败的结果。
                return res
        # 全部接受：记下目标大小。
        self.elastic_pending_ep_size = responses[0].pending_ep_size
        # 记下状态。
        self.elastic_scale_phase = responses[0].scale_phase
        # 清空错误。
        self.elastic_last_error = None
        # 返回第一个回复，内容都一样。
        return responses[0]

    # 【干什么】收到"会话已打开"的回复，唤醒等待的人。
    def _handle_open_session_req_output(self, recv_obj):
        # 找到在等它的 Future。
        future = self.session_futures.get(recv_obj.session_id)
        # 没有人在等了（例如已经超时）。
        if future is None:
            logger.warning(
                "Open session response arrived after waiter cleanup: %s",
                recv_obj.session_id,
            )
            # 忽略。
            return
        # 还没有结果。
        if not future.done():
            # 成功就给会话编号，失败就给 None。
            future.set_result(recv_obj.session_id if recv_obj.success else None)

    # 【干什么】收到一份"从磁盘更新权重"的回复。
    def _handle_update_weights_from_disk_req_output(self, recv_obj):
        # 只需要一份回复。
        if self.model_update_expected_workers == 1:
            # 直接交给等待的人。
            self.model_update_result.set_result(recv_obj)
        # 需要多份回复。
        else:
            # 先攒着。
            self.model_update_tmp.append(recv_obj)
            # 攒齐了。
            if len(self.model_update_tmp) == self.model_update_expected_workers:
                # 一起交给等待的人。
                self.model_update_result.set_result(self.model_update_tmp)

    # 【干什么】检查请求要用的 LoRA。没用 LoRA 时马上返回。
    async def _validate_and_resolve_lora(
        # 请求。
        self, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ) -> None:
        # 没有指定 LoRA。
        if not obj.lora_path:
            # 不用做。
            return

        # 服务没有开启 LoRA。
        if not self.enable_lora:
            # 找出第一个 LoRA 的名字，用在报错信息里。
            first_adapter = (
                obj.lora_path
                if isinstance(obj.lora_path, str)
                else next((a for a in obj.lora_path if a), None)
            )

            # 报错，并告诉用户怎么开启。
            raise ValueError(
                f"LoRA adapter '{first_adapter}' was requested, but LoRA is not enabled. "
                "Please launch the server with --enable-lora flag and preload adapters "
                "using --lora-paths or /load_lora_adapter endpoint."
            )

        # 找到 LoRA 对应的内部编号。
        await self._resolve_lora_path(obj)

    # 【干什么】LoRA 名字 → 内部编号。如果它被换出了显存，就重新加载。
    async def _resolve_lora_path(self, obj: Union[GenerateReqInput, EmbeddingReqInput]):
        # 整批用同一个。
        if isinstance(obj.lora_path, str):
            # 去重后的名字，只有一个。
            unique_lora_paths = set([obj.lora_path])
        # 每条请求各自指定。
        else:
            # 去重。
            unique_lora_paths = set(obj.lora_path)

        # 用到的种类超过了显存里能放的数量。
        if (
            get_lora().max_loaded_loras is not None
            and len(unique_lora_paths) > get_lora().max_loaded_loras
        ):
            # 报错。
            raise ValueError(
                f"Received request with {len(unique_lora_paths)} unique loras requested "
                f"but max loaded loras is {get_lora().max_loaded_loras}"
            )

        # 找出当前没有加载的。
        # Reload all existing LoRA adapters that have been dynamically unloaded
        unregistered_loras = await self.lora_registry.get_unregistered_loras(
            unique_lora_paths
        )
        # 逐个处理。
        for lora_path in unregistered_loras:
            # None 表示不用 LoRA。
            if lora_path is None:
                # 跳过。
                continue

            # 从来没有加载过，不知道去哪里找。
            if lora_path not in self.lora_ref_cache:
                # 报错。
                raise ValueError(
                    f"Got LoRA adapter that has never been loaded: {lora_path}\n"
                    f"All loaded adapters: {self.lora_ref_cache.keys()}."
                )

            logger.info(f"Reloading evicted adapter: {lora_path}")
            # 取出以前保存的信息。
            new_lora_ref = self.lora_ref_cache[lora_path]
            # 重新加载。
            load_result = await self.load_lora_adapter(
                LoadLoRAAdapterReqInput(
                    lora_name=new_lora_ref.lora_name,
                    lora_path=new_lora_ref.lora_path,
                    pinned=new_lora_ref.pinned,
                )
            )
            # 失败，而且不是因为"已经加载"（可能别的请求刚好也在加载它）。
            if (
                not load_result.success
                and "already loaded" not in load_result.error_message
            ):
                # 报错。
                raise ValueError(
                    f"Failed to implicitly load LoRA adapter {lora_path}: {load_result.error_message}"
                )

        # 取得内部编号，同时使用计数加 1，防止用到一半被卸载。
        # Look up the LoRA ID from the registry and start tracking ongoing LoRA requests.
        obj.lora_id = await self.lora_registry.acquire(obj.lora_path)
        # 已经拆分好的子请求。
        # Propagate lora_id to any sub-objects already cached by __getitem__.
        for i, sub_obj in obj.__dict__.get("_sub_obj_cache", {}).items():
            # 也要写上编号。
            sub_obj.lora_id = (
                obj.lora_id[i] if isinstance(obj.lora_id, list) else obj.lora_id
            )

    # 【干什么】为请求创建 ReqState，登记到 rid_to_state。一批请求就登记多条。
    # [坑] rid 重复会直接报错：结果是靠 rid 认领的，重复了就分不清该给谁。
    def _init_req_state(
        self,
        # 用户的请求，一条或一批。
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        # HTTP 请求对象，只用来取追踪信息。
        request: Optional[fastapi.Request] = None,
    ):
        # 请求的到达时间。
        created_time = obj.received_time

        # [略过] 外部传来的追踪信息，默认没有。
        external_trace_header = None
        # 开启了链路追踪才处理。
        if self.enable_trace:
            # 请求对象里直接带了，
            if obj.external_trace_header:
                # 就用它。
                # When the request comes from the rust grpc server or Engine there isn't a
                # real request object but we still need to propagate the trace context from
                # the trace context that is explicitly passed in
                external_trace_header = obj.external_trace_header
            # 否则从 HTTP 头里找。
            elif request:
                # 提取追踪信息。
                external_trace_header = extract_trace_headers(request.headers)
                # 存回请求对象，之后要传给调度器。
                obj.external_trace_header = external_trace_header

        # 单条请求，
        # Normalize single/batch into a uniform list of (rid, sub_obj, bootstrap_room)
        if not hasattr(obj, "is_single") or obj.is_single:
            # 也包成只有一项的列表，后面可以统一处理。
            items = [(obj.rid, obj, getattr(obj, "bootstrap_room", None))]
        else:
            # 一批请求，拆成多项。
            items = [
                (
                    # 第 i 条的编号。
                    obj.rid[i],
                    # 第 i 条的内容，由 GenerateReqInput.__getitem__ 取出。
                    obj[i],
                    (
                        # [略过] PD 分离用的配对编号。
                        obj.bootstrap_room[i]
                        # 有才取，
                        if hasattr(obj, "bootstrap_room") and obj.bootstrap_room
                        # 没有就是 None。
                        else None
                    ),
                )
                # 逐条处理。
                for i in range(len(obj.rid))
            ]

        # 用来检查这一批内部有没有重复。
        rids = set()
        # 只需要编号。
        for rid, _, _ in items:
            # 与正在处理的请求重复，或者这一批内部重复，
            if rid in self.rid_to_state or rid in rids:
                # 就报错。
                raise ValueError(f"Duplicate request ID detected: {rid}")
            # 记下来。
            rids.add(rid)

        # 先放在临时字典里，全部建好再一起登记，避免只登记了一半。
        new_states = {}
        # 逐条创建。
        for rid, sub_obj, bootstrap_room in items:
            # 时间记录。
            time_stats = APIServerReqTimeStats(disagg_mode=self.disaggregation_mode)
            # 创建状态：结果列表为空、未结束、一个新的铃、请求内容、时间记录。
            state = ReqState([], False, asyncio.Event(), sub_obj, time_stats)
            # [略过] 开启了追踪，
            if self.enable_trace:
                # 就初始化这个请求的追踪信息。
                time_stats.init_trace_ctx(rid, bootstrap_room, external_trace_header)
            # 记下到达时间，延迟从这里算起。
            time_stats.set_created_time(created_time)
            # 放进临时字典。
            new_states[rid] = state

        # 一起登记。
        self.rid_to_state.update(new_states)

    # 【干什么】请求处理中途出错时收尾。
    #   没发给调度器 → 直接删除登记
    #   已经发出去   → 通知调度器取消，等它回话后再由正常流程删除
    def _release_req_states_on_failure(self, request_states: Dict[str, ReqState]):
        """Release rid_to_state entries created for a failed handler.

        Undelivered states are removed locally. Dispatched requests are aborted
        and retained until the scheduler response removes them.
        """
        # 逐个处理本次请求创建的状态。
        for rid, state in request_states.items():
            # 查一下表里现在的状态。
            current_state = self.rid_to_state.get(rid)
            # 还在表里，说明没有正常结束。
            if current_state is not None:
                # 编号相同，但已经是另一个新请求了，
                # A completed request's rid may already belong to a newer request.
                if current_state is not state:
                    # 不能动它。
                    continue
                # 已经发给调度器，
                if state.dispatched:
                    try:
                        # 就通知它取消。等它回话后，由 _handle_batch_output 或取消流程删
                        # 除。
                        self.abort_request(rid)
                    # 通知失败也不能中断，后面还有其他请求要清理。
                    except Exception:
                        logger.exception(
                            "Failed to abort request %s during cleanup", rid
                        )
                else:
                    # 还没发出去，调度器不知道它，直接删除。
                    del self.rid_to_state[rid]
                    # 归还 LoRA 的占用。
                    self._release_lora_once(state)
            # [略过] 编码器那边可能还在等通知，
            dispatch_ready = self.encoder_dispatch_ready.pop(rid, None)
            # 有的话，
            if dispatch_ready is not None:
                # 放它走，避免一直等下去。
                dispatch_ready.set()

    # [略过] 【干什么】把"编码器出错"转告调度器，让它不要再等图片特征。
    def _forward_encoder_dispatch_error(self, error: EncoderDispatchErrorReq) -> None:
        # 请求还在。
        if error.rid in self.rid_to_state:
            # 转发。
            self._dispatch_to_scheduler(error)

    # [略过] 【干什么】同上，但可以在其他线程里调用。
    def _schedule_encoder_dispatch_error(self, error: EncoderDispatchErrorReq) -> None:
        # [并发] 其他线程不能直接操作事件循环，要用这个方法把工作交过去。
        self.event_loop.call_soon_threadsafe(
            self._forward_encoder_dispatch_error, error
        )

    # [略过] 【干什么】决定图片交给编码器处理，还是在本地处理。
    def _should_dispatch_to_encoder(
        # 请求。
        self, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ) -> bool:
        # 一批请求。
        if obj.batch_size > 1:
            logger.warning(
                "Batch request (batch_size=%d) is not supported in EPD disaggregation mode; skipping encoder dispatch.",
                obj.batch_size,
            )
            # 不支持。
            return False
        # 不是生成请求，或没有图片。
        if not isinstance(obj, GenerateReqInput) or not obj.contains_mm_input():
            # 不需要。
            return False

        # 小工具：数一数有几项。
        # Count image / video / audio items for dispatch threshold
        def _count_mm_items(data):
            # 列表数个数；单个算 1；没有算 0。
            return (
                len(data) if isinstance(data, list) else (1 if data is not None else 0)
            )

        # 图片、视频、音频加起来。
        total_mm_items = (
            _count_mm_items(getattr(obj, "image_data", None))
            + _count_mm_items(getattr(obj, "video_data", None))
            + _count_mm_items(getattr(obj, "audio_data", None))
        )
        # 数量多才值得发给编码器，少的话本地处理更快。
        return total_mm_items >= envs.SGLANG_ENCODER_DISPATCH_MIN_ITEMS.get()

    # [略过] 【干什么】编码分离模式：把图片发给编码器。
    def _handle_epd_disaggregation_encode_request(
        # 请求。
        self, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ):
        """Handle EPD-disaggregation mode encoding request."""
        # 有图片的生成请求。
        if isinstance(obj, GenerateReqInput) and obj.contains_mm_input():
            # 默认发给编码器。
            # dispatch to encoder by default
            should_dispatch = True
            # 开了自动选择。
            if get_disagg().enable_adaptive_dispatch_to_encoder:
                # 按数量决定。
                should_dispatch = self._should_dispatch_to_encoder(obj)

            # 要发。
            # Set need_wait_for_mm_inputs flag based on whether we dispatch to encoder
            # This flag will be used in _tokenize_one_request to determine processing path
            if should_dispatch:
                # 标记：需要等编码器的结果。
                obj.need_wait_for_mm_inputs = True
                # 编码器会把结果直接送给调度器，所以现在就要发出请求。
                if get_disagg().encoder_transfer_backend in [
                    "zmq_to_scheduler",
                    "mooncake",
                ]:
                    # 调用链信息，默认没有。
                    time_stats_json = None
                    # 开了调用链追踪。
                    if self.enable_trace:
                        # 取出状态。
                        state = self.rid_to_state.get(obj.rid)
                        # 存在。
                        if state is not None:
                            # 转成 JSON。
                            time_stats_json = state.time_stats.encode_json()

                    # 发给编码器。
                    dispatch_ready = self.mm_receiver.send_encode_request(
                        obj,
                        time_stats_json=time_stats_json,
                        on_dispatch_error=self._schedule_encoder_dispatch_error,
                    )
                    # 需要等它准备好。
                    if dispatch_ready is not None:
                        # 登记，发送前会检查。
                        self.encoder_dispatch_ready[obj.rid] = dispatch_ready
            # 在本地处理。
            else:
                # 不用等。
                obj.need_wait_for_mm_inputs = False

    # [略过] 【干什么】把请求的统计信息变成调用链追踪需要的格式。
    def convert_to_span_attrs(
        self,
        # 请求的状态。
        state: ReqState,
        # 整批结果。
        recv_obj: Union[
            BatchStrOutput,
            BatchEmbeddingOutput,
            BatchTokenIDOutput,
        ],
        # 本请求是第几条。
        i: int,
        # 本请求的统计。
        request_stats: RequestOutputStats,
    ) -> Dict[str, Any]:
        """Convert attributes to span attributes."""
        # 存放结果。
        span_attrs = {}

        # 没开追踪。
        if not self.enable_trace:
            # 返回空的。
            return span_attrs

        # 不是向量请求，才有输出 token。
        # Token usage attributes
        if not isinstance(recv_obj, BatchEmbeddingOutput):
            # 输出了多少个 token。
            span_attrs[SpanAttributes.GEN_AI_USAGE_COMPLETION_TOKENS] = (
                recv_obj.completion_tokens[i]
            )
        # 输入有多少个 token。
        span_attrs[SpanAttributes.GEN_AI_USAGE_PROMPT_TOKENS] = (
            request_stats.prompt_tokens
        )
        # 其中多少个命中了前缀缓存。
        span_attrs[SpanAttributes.GEN_AI_USAGE_CACHED_TOKENS] = (
            request_stats.cached_tokens
        )

        # 请求编号。
        # Request identifiers
        span_attrs[SpanAttributes.GEN_AI_REQUEST_ID] = (
            str(state.obj.rid) if state.obj.rid else None
        )

        # 采样参数，没有就用空字典。
        # Sampling parameters
        sampling_params = state.obj.sampling_params or {}

        # 填了最多生成多少个。
        if max_new_tokens := sampling_params.get("max_new_tokens"):
            # 记录。
            span_attrs[SpanAttributes.GEN_AI_REQUEST_MAX_TOKENS] = max_new_tokens

        # 填了 top_p。
        if top_p := sampling_params.get("top_p"):
            # 记录。
            span_attrs[SpanAttributes.GEN_AI_REQUEST_TOP_P] = top_p

        # 填了温度。
        if temperature := sampling_params.get("temperature"):
            # 记录。
            span_attrs[SpanAttributes.GEN_AI_REQUEST_TEMPERATURE] = temperature

        # 填了 top_k。
        if top_k := sampling_params.get("top_k"):
            # 记录。
            span_attrs[SpanAttributes.GEN_AI_REQUEST_TOP_K] = top_k

        # 填了要几个答案。
        if n := sampling_params.get("n"):
            # 记录。
            span_attrs[SpanAttributes.GEN_AI_REQUEST_N] = n

        # 模型名。
        # Response attributes
        span_attrs[SpanAttributes.GEN_AI_RESPONSE_MODEL] = self.served_model_name

        # 结束原因。
        finish_reason = (
            recv_obj.finished_reasons[i].get("type")
            if recv_obj.finished_reasons[i]
            else None
        )
        # 有结束原因。
        if finish_reason:
            # 按规范要写成列表。
            span_attrs[SpanAttributes.GEN_AI_RESPONSE_FINISH_REASONS] = json.dumps(
                [finish_reason]
            )

        # Latency attributes are added by set_finished_time(), which stamps
        # finished_time before deriving them.

        # 返回。
        return span_attrs

    # 【干什么】没写优先级时补上默认值，并检查范围。
    def _set_default_priority(self, obj: Union[GenerateReqInput, EmbeddingReqInput]):
        """Set the default priority and validate the signed 64-bit range."""
        # 开了优先级调度，用户没填，并且有默认值。
        if (
            self.enable_priority_scheduling
            and obj.priority is None
            and self.default_priority_value is not None
        ):
            # 补上。
            obj.priority = self.default_priority_value
        # 1 << 63 是 2 的 63 次方。优先级要能存进 64 位整数。
        if obj.priority is not None and not -(1 << 63) <= obj.priority < (1 << 63):
            # 报错。
            raise ValueError(
                "priority must be a signed 64-bit integer "
                "between -9223372036854775808 and 9223372036854775807"
            )


# 【干什么】服务的三种状态。
class ServerStatus(Enum):
    # 正常。
    Up = "Up"
    # 启动中。
    Starting = "Starting"
    # 不健康。
    UnHealthy = "UnHealthy"


# 【干什么】包在后台任务外面：出现异常时打印出来，并结束整个程序。
# 为什么需要：asyncio 后台任务出错时默认没有任何提示。
# 如果 handle_loop 悄悄停了，所有请求都会永远等下去。
async def print_exception_wrapper(func):
    """
    Sometimes an asyncio function does not print exception.
    We do another wrapper to handle the exception.
    """
    try:
        # 执行真正的任务。
        await func()
    # 出错了。
    except Exception:
        logger.error(f"TokenizerManager hit an exception: {traceback.format_exc()}")
        # 任务是 TokenizerManager 的方法。
        if hasattr(func, "__self__") and isinstance(func.__self__, TokenizerManager):
            # 保存现场。
            func.__self__.dump_requests_before_crash()
        # 结束所有进程，包括自己。
        kill_process_tree(os.getpid(), include_parent=True)
        # 退出。通常走不到这里，因为上一行已经结束了自己。
        sys.exit(1)


# 【干什么】加载多模态模型的 processor。
def get_processor_wrapper():
    # 按配置加载。
    return get_processor(
        get_serving().tokenizer_path,
        tokenizer_mode=get_serving().tokenizer_mode,
        trust_remote_code=get_model().trust_remote_code,
        revision=get_model().revision,
        image_processor_backend=get_mm().image_processor_backend,
        tokenizer_backend=get_serving().tokenizer_backend,
        model_name=get_model().model_path,
    )


# 【干什么】处理系统信号。
# SIGTERM：别人要求我正常退出（例如 kubectl delete）。
# SIGQUIT：子进程出错时发给我的。
class SignalHandler:
    # 创建时传入 TokenizerManager。
    def __init__(self, tokenizer_manager: TokenizerManager):
        # 存起来。
        self.tokenizer_manager = tokenizer_manager

    # 【干什么】收到 SIGTERM。
    def sigterm_handler(self, signum=None, frame=None):
        logger.warning(
            f"SIGTERM received. {signum=} {frame=}. Draining requests and shutting down..."
        )
        # 只改标记。真正的退出流程在 sigterm_watchdog 里。
        # 信号处理函数会打断正在执行的代码，所以要尽量少做事。
        self.tokenizer_manager.gracefully_exit = True

    # 【干什么】收到 SIGQUIT：子进程崩溃了。
    def running_phase_sigquit_handler(self, signum=None, frame=None):
        logger.error(
            f"SIGQUIT received. {signum=}, {frame=}. It usually means one child failed."
        )
        # 有监视子进程的线程。
        # Stop subprocess watchdog before killing processes to prevent false-positive
        # crash detection during normal shutdown
        if self.tokenizer_manager._subprocess_watchdog is not None:
            # 先停掉，避免它重复报告。
            self.tokenizer_manager._subprocess_watchdog.stop()
        # 保存现场。
        self.tokenizer_manager.dump_requests_before_crash()
        # 结束所有进程。少了一张卡，引擎就无法工作了。
        kill_process_tree(os.getpid())


# Note: request abort handling logic
# We should handle all of the following cases correctly.
#
# | entrypoint | is_streaming | status          | abort engine    | cancel asyncio task   | rid_to_state                |
# | ---------- | ------------ | --------------- | --------------- | --------------------- | --------------------------- |
# | http       | yes          | validation      | background task | fast api              | del in _handle_abort_req    |
# | http       | yes          | waiting queue   | background task | fast api              | del in _handle_abort_req    |
# | http       | yes          | running         | background task | fast api              | del in _handle_batch_output |
# | http       | no           | validation      | http exception  | http exception        | del in _handle_abort_req    |
# | http       | no           | waiting queue   | type 1          | type 1 exception      | del in _handle_abort_req    |
# | http       | no           | running         | type 3          | type 3 exception      | del in _handle_batch_output |
#


# 【干什么】多个 tokenizer 进程时，用哪个类。
def get_tokenizer_worker_class(server_args: ServerArgs) -> Type[TokenizerManager]:
    # 从参数里取得。
    worker_class = server_args.get_tokenizer_worker_class()
    # 不是一个类，或者不是 TokenizerManager 的子类。
    if not isinstance(worker_class, type) or not issubclass(
        worker_class, TokenizerManager
    ):
        # 报错。
        raise TypeError(
            "ServerArgs.get_tokenizer_worker_class() must return a TokenizerManager "
            f"subclass, got {worker_class!r}"
        )

    # 返回。
    return worker_class


# 【干什么】在消息上写明"结果送回哪个 tokenizer 进程"。
def stamp_http_worker_ipc(obj: Any, ipc_name: str) -> None:
    # 单条消息。
    if isinstance(obj, BaseReq):
        # 写一个地址。
        obj.http_worker_ipc = ipc_name
    # 一批分好词的请求。
    elif isinstance(
        obj, (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput)
    ):
        # 逐条处理。
        for req in obj:
            # 每条都写。
            req.http_worker_ipc = ipc_name
    # 其他的批量消息。
    elif isinstance(obj, BaseBatchReq):
        # 每条请求一个地址，都相同。
        obj.http_worker_ipcs = [ipc_name] * len(obj.rids)
