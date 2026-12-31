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
# 【这个文件管什么】进程之间传递的所有消息长什么样。只有数据，几乎没有逻辑。
# 【在全局的位置】TokenizerManager、Scheduler、DetokenizerManager 都从这里取消息类型。
# 【对照 nano-vllm】没有对应物。nano-vllm 多卡时传的是"方法名 + 参数"。
# 【建议阅读顺序】不必通读，先认识一条请求会用到的这几个：
#
#   GenerateReqInput          用户 → TokenizerManager      文本
#   TokenizedGenerateReqInput TokenizerManager → Scheduler token id
#   BatchTokenIDOutput        Scheduler → Detokenizer      新 token id
#   BatchStrOutput            Detokenizer → TokenizerManager  新文本
#   AbortReq                  TokenizerManager → Scheduler 取消请求
#
# 【第一遍可跳过】其余都是控制命令（清缓存、换权重、LoRA、性能分析……）
# ============================================================
"""
The definition of objects transferred between different
processes (TokenizerManager, DetokenizerManager, Scheduler).

Keep this file focused on IPC struct definitions so it stays concise. Put
normalizers, helper utilities, and future non-struct logic in the owning module
instead, such as sglang.srt.utils.common.
"""

from __future__ import annotations

import copy
import logging
import pickle
import uuid
from array import array
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

import msgspec
import numpy as np
import torch
import zmq
import zmq.asyncio
from pydantic import PlainValidator

from sglang.srt.beam_search.types import BeamSearchSequence
from sglang.srt.environ import envs
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.managers.embed_types import PositionalEmbeds
from sglang.srt.managers.incremental_detokenize import DetokenizeHeader
from sglang.srt.managers.kv_hints import KvHintsEnvelope, decode_kv_hints_envelope
from sglang.srt.managers.req_types import (
    MultimodalProcessorOutput,
    ReturnHiddenStatesMode,
    SamplingLogprobsMode,
    get_return_hidden_states_mode,
)
from sglang.srt.multimodal.media_io import ImageData, VideoData
from sglang.srt.multimodal.mm_utils import batch_single_media_input, has_valid_data
from sglang.srt.multimodal.modality import Modality
from sglang.srt.observability.req_time_stats import SchedulerOutputTimeStats
from sglang.srt.sampling.sampling_mask import SamplingMaskChunk
from sglang.srt.sampling.sampling_params import SamplingParams, validate_n
from sglang.srt.utils.field_validators import validate_optional_list_i64_1d_2d
from sglang.srt.utils.msgpack_utils import (
    dec_hook,
    enc_hook,
    ext_hook,
    pickle_unfaithful_values,
    unpickle_values,
)
from sglang.srt.utils.msgspec_utils import (
    Base64Bytes,
    msgspec_struct_pydantic_core_schema,
)
from sglang.srt.utils.rid_utils import expand_base_rid
from sglang.srt.utils.weight_versions import WeightVersionSpans

# Handle serialization of Image for pydantic
if TYPE_CHECKING:
    from PIL.Image import Image
else:
    Image = Any

logger = logging.getLogger(__name__)


# 【一句话】跨进程传递的单条消息的基类。
# 怎么读：tag=True 会在数据里写上类型名，对方才知道还原成哪个类；
# array_like=True 只按顺序存值、不存字段名，数据更小。
# [坑] 因为按顺序存，新字段只能加在末尾，否则新旧版本对不上。
class BaseReq(msgspec.Struct, tag=True, kw_only=True, array_like=True):
    """Base for single-request IPC payloads."""

    # 请求编号。发送和返回都靠它对应。
    rid: Optional[str] = None
    # [略过] 多个分词进程时，结果该送回哪一个；只有一个时是 None。
    http_worker_ipc: Optional[str] = None

    # [略过] 让 FastAPI 能识别这种类，用来检查 HTTP 请求的格式。
    @classmethod
    # 由 pydantic 自动调用。
    def __get_pydantic_core_schema__(cls, source, handler):
        # 返回格式说明。
        return msgspec_struct_pydantic_core_schema(cls, handler)


# 【一句话】一批消息的基类。与 BaseReq 的区别：编号是一个列表。
class BaseBatchReq(msgspec.Struct, tag=True, kw_only=True, array_like=True):
    """Base for batched IPC payloads."""

    # 这一批里每个请求的编号。
    rids: Optional[List[str]] = None
    # [略过] 每个请求的结果该送回哪个分词进程。
    # Used by batch messages whose items are parallel arrays, such as scheduler
    # outputs. Tokenized input batches store routing on batch[i].http_worker_ipc
    # because the scheduler unpacks them into single-request handlers.
    http_worker_ipcs: Optional[List[Optional[str]]] = None

    # [略过] 与上面相同，供 FastAPI 使用。
    @classmethod
    # 由 pydantic 自动调用。
    def __get_pydantic_core_schema__(cls, source, handler):
        # 返回格式说明。
        return msgspec_struct_pydantic_core_schema(cls, handler)


# [略过] 图片处理失败时的错误信息，只影响这一条请求。
class MMInputsProcessError(msgspec.Struct, frozen=True):
    """Request-local multimodal input failure produced after tokenizer fanout."""

    # 错误说明。
    message: str


# [略过] beam search（同时保留多个候选答案的搜索方式）的结果。
class BeamSearchOutput(BaseBatchReq, kw_only=True):
    # 所有候选答案。
    sequences: List[BeamSearchSequence]


# 【干什么】把 msgpack 传不了的对象先转成一段字节，再装进来。
# 只有关闭 pickle 传输时才会用到，默认用不到。
class PickleWrapper(msgspec.Struct, tag=True, array_like=True):
    """Wraps an arbitrary Python object as pickle-serialized bytes for msgpack IPC.

    In msgpack mode, fields that carry opaque or non-msgspec-typed payloads
    (e.g. multimodal inputs, time stats, customized info) are stored as
    PickleWrapper so the outer struct can still be msgpack-encoded.  In pickle
    mode (_USE_PICKLE_IPC=True), wrap_as_pickle / unwrap_from_pickle are no-ops
    and this class is not used on the wire.
    """

    # 转换后的字节。
    data: bytes


# 【干什么】多轮对话的参数：接着哪个会话、从哪里接。
# [例] 历史有 100 个 token，offset=80，新输入 5 个 → 保留前 80 个，再接上新的 5 个。
# Parameters for a session
class SessionParams(msgspec.Struct, kw_only=True, array_like=True):
    # 会话编号。
    # The session identifier. Used by the scheduler to look up or create the
    # Session object that groups all requests in a multi-turn conversation.
    id: Optional[str] = None
    # 接着会话里的哪一轮。不填时，流式会话接最近一轮。
    # A request identifier *within* the session: the turn to continue from. A
    # non-streaming session keeps every turn by rid, so a new turn may continue
    # from any of them. When None, a streaming session continues from its
    # latest turn and a non-streaming one starts with no history.
    rid: Optional[str] = None
    # 从历史的第几个 token 处接上新内容。不填就接在末尾。
    # Token-level insertion point. When set, the new request's tokens are
    # spliced into the accumulated context at this position instead of being
    # appended at the end (i.e. ``context[:offset] + new_tokens``).
    offset: Optional[int] = None
    # [略过] 已经不支持。保留它是为了不打乱后面字段的顺序。
    # Unsupported: a request that sets it is rejected. The field keeps the
    # positional (array_like) wire layout of the fields after it.
    replace: Optional[bool] = None
    # 是否丢掉上一轮模型的输出，只保留输入。
    # When True, the previous request's generated output tokens are excluded
    # from the accumulated context so the new turn sees only the original input.
    # Not supported in streaming sessions.
    drop_previous_output: Optional[bool] = None


# Type definitions for multimodal input data
# Individual data item types for each modality
ImageDataInputItem = Union[str, bytes, Dict[str, Any], ImageData, Image]
AudioDataInputItem = Union[str, bytes, Dict[str, Any]]
VideoDataInputItem = Union[str, bytes, Dict[str, Any], VideoData]
# Union type for any multimodal data item
MultimodalDataInputItem = Union[
    ImageDataInputItem, VideoDataInputItem, AudioDataInputItem
]
# Format types supporting single items, lists, or nested lists for batch processing
MultimodalDataInputFormat = Union[
    List[List[MultimodalDataInputItem]],
    List[MultimodalDataInputItem],
    MultimodalDataInputItem,
]

# Each routing label is copied into every BlockStored span that covers its
# item, so a long label multiplies KV event payloads.
MAX_MM_ROUTING_LABEL_BYTES = 128


# 【干什么】数一条请求里一共有几个图片、视频和音频。
def _mm_input_count(*media) -> int:
    """Media inputs in one request's image, video and audio data."""
    # 计数。
    count = 0
    # 依次看图片、视频、音频。
    for data in media:
        # 是列表。
        if isinstance(data, list):
            # 数里面不是 None 的有几个。
            count += sum(item is not None for item in data)
        # 只有一个。
        elif data is not None:
            # 加 1。
            count += 1
    # 返回总数。
    return count


# [略过] 【干什么】检查路由标签：每个图片或音视频要有一个，而且不能太长。
def _check_mm_routing_labels(labels, field_name: str, input_count: int) -> None:
    """Require one string per media input, each at most MAX_MM_ROUTING_LABEL_BYTES."""
    # 必须是列表。
    if not isinstance(labels, list):
        # 报错。
        raise ValueError(f"{field_name} must be a list of strings")
    # 数量要一致。
    if len(labels) != input_count:
        # 报错。
        raise ValueError(
            f"{field_name} has {len(labels)} labels for {input_count} "
            "image, video and audio inputs"
        )
    # 逐个检查。
    for label in labels:
        # 必须是字符串。
        if not isinstance(label, str):
            # 报错。
            raise ValueError(f"{field_name} must contain only strings")
        # 按字节算长度，一个汉字占 3 个字节。
        if len(label.encode("utf-8")) > MAX_MM_ROUTING_LABEL_BYTES:
            # 报错。
            raise ValueError(
                f"{field_name} has a label longer than "
                f"{MAX_MM_ROUTING_LABEL_BYTES} bytes"
            )


# 【一句话】用户的原始请求，还没分词。
# 【谁创建，活多久】HTTP 服务或 Engine.generate 创建，只在主进程里使用。
# 【关键字段】
#   rid              请求的唯一编号，整条链路都靠它认人；不填会自动生成
#   text / input_ids 二选一：给文本，或直接给 token id
#   sampling_params  温度、最大长度等
#   stream           是否流式返回
# [坑] 一个对象既可以是单条请求，也可以是一批（各字段变成列表），用 is_single 区分。
@dataclass
class GenerateReqInput:
    # 请求编号。不填会自动生成；一批请求可以只给一个，会自动加上 _0、_1 等后缀。
    # Request ID(s). If omitted, generated during normalization. For batch
    # requests, a string is expanded to per-item IDs using it as a prefix.
    rid: Optional[Union[str, List[str]]] = field(default=None, kw_only=True)
    # 同一个会话的多次请求可以用相同的编号。它只是标记，不改变 prompt。
    # Stable identity shared by requests in the same session. Unlike
    # session_params, this does not alter or reconstruct the prompt.
    session_id: Optional[str] = field(default=None, kw_only=True)
    # prompt 文本。一条是字符串，一批是列表。
    # The input prompt. It can be a single prompt or a batch of prompts.
    text: Optional[Union[List[str], str]] = None
    # 直接给 token id，可以省去分词。给了 text 时一般不用它。
    # The token ids for text.
    # Use C-loop validator to replace Pydantic per-element type check for efficiency.
    input_ids: Annotated[
        Optional[Union[List[List[int]], List[int]]],
        PlainValidator(validate_optional_list_i64_1d_2d),
    ] = None
    # [略过] 直接给输入向量，跳过词嵌入那一步。
    # The embeddings for input_ids; one can specify either text or input_ids or input_embeds.
    input_embeds: Optional[Union[List[List[List[float]]], List[List[float]]]] = None
    # 图片，可以是文件名、网址或 base64。
    # The image input. It can be an image instance, file name, URL, or base64 encoded string.
    # Can be formatted as:
    # - Single image for a single request
    # - List of images (one per request in a batch)
    # - List of lists of images (multiple images per request)
    # See also python/sglang/srt/utils.py:load_image for more details.
    image_data: Optional[MultimodalDataInputFormat] = None
    # 视频，格式同上。
    # The video input. Like image data, it can be a file name, a url, or base64 encoded string.
    video_data: Optional[MultimodalDataInputFormat] = None
    # 音频，格式同上。
    # The audio input. Like image data, it can be a file name, a url, or base64 encoded string.
    audio_data: Optional[MultimodalDataInputFormat] = None
    # [略过] 用户自己算好的图片哈希，只当作路由提示。
    # Optional per-image hashes the caller has already computed (hex strings).
    # Single request: one hash per image. Batch request: either one hash per
    # request when each request has one image, or one list of hashes per request.
    # Legacy routing hints, ignored for cache identity. The server identifies
    # actual content, shape, dtype, and processor configuration independently;
    # identical caller hashes cannot authorize sharing between different media.
    mm_hashes: Optional[Union[List[str], List[List[str]]]] = None
    # [略过] 给外部调度系统看的标签，不影响推理。
    # Optional caller routing labels, one opaque string per media input: the
    # image_data labels first, then video_data, then audio_data, each in input
    # order. The count must equal the request's media inputs. An empty string
    # leaves an input unlabeled. Labels are matched to processed items within
    # each media type, since each type's inputs fill its placeholders in
    # order; a type whose processing does not yield one item per input stays
    # unlabeled. Each label is at most
    # MAX_MM_ROUTING_LABEL_BYTES in UTF-8. Batch request: one list per request,
    # or one string for a request with one input. Routing metadata only: they
    # never affect identity, caching or reuse. KV events in the "dynamo"
    # format report them back as `mm_routing_spans` on BlockStored; other
    # formats ignore them.
    mm_routing_labels: Optional[Union[List[str], List[List[str]]]] = None
    # [略过] 用来核对收到的图片内容对不对。
    # Optional `sha256:<64-hex>` identities verified against original media
    # contents. They do not replace the embedding/prefix-cache identity.
    mm_content_hashes: Optional[
        Union[List[Optional[str]], List[List[Optional[str]]]]
    ] = None
    # [略过] 是否同时处理视频里的声音。
    # Whether to extract and process audio from video inputs.
    use_audio_in_video: bool = False
    # [略过] 处理视频的选项。
    # Optional request-scoped video processor configuration.
    video_config: Optional[Dict[str, Any]] = None
    # 采样参数：temperature、top_p、max_new_tokens 等。
    # 相当于 nano-vllm 的 SamplingParams。
    # The sampling_params. See descriptions below.
    sampling_params: Optional[Union[List[Dict[str, Any]], Dict[str, Any]]] = None
    # [略过] 文本水印的设置。
    watermark: Any = None
    # 是否返回每个 token 的对数概率。
    # Whether to return logprobs.
    return_logprob: Optional[Union[List[bool], bool]] = None
    # 从 prompt 的第几个 token 开始返回。-1 表示只返回生成部分。
    # If return logprobs, the start location in the prompt for returning logprobs.
    # By default, this value is "-1", which means it will only return logprobs for output tokens.
    logprob_start_len: Optional[Union[List[int], int]] = None
    # 每个位置返回概率最高的前几个 token。
    # If return logprobs, the number of top logprobs to return at each position.
    top_logprobs_num: Optional[Union[List[int], int]] = None
    # 额外想看哪几个 token 的概率，例如 "是" 和 "否"。
    # If return logprobs, the token ids to return logprob for.
    token_ids_logprob: Optional[Union[List[List[int]], List[int]]] = None
    # [略过] 是否返回每一步有哪些候选 token（经过 top_p 等筛选后剩下的）。
    # Whether to return each output token's sampling support and behavior logprob.
    return_sampling_mask: Optional[Union[List[bool], bool]] = None
    # [略过] 只返回选中的 token 的概率，还是返回全部候选的概率。
    # Return either the selected token's behavior logprob or behavior logprobs for
    # the full sampling support. When omitted, selected mode is used if
    # return_sampling_mask is enabled.
    sampling_logprobs_mode: Optional[
        Union[List[Optional[SamplingLogprobsMode]], SamplingLogprobsMode]
    ] = None
    # 返回 logprob 时，是否同时带上 token 的文字。
    # Whether to detokenize tokens in text in the returned logprobs.
    return_text_in_logprobs: bool = False
    # [略过] prompt 部分用压平的数组返回，数据量大时更快。
    # Return prompt top logprobs as flat arrays plus shape metadata instead of
    # the nested per-position [logprob, token_id, text] lists.
    return_flat_raw_top_logprobs: bool = False
    # [略过] 生成部分也用压平的数组返回，只在结束时给。
    # Return output top logprobs the same way, on the finished response only.
    return_flat_raw_output_top_logprobs: bool = False
    # [略过] 把上面的数组转成 base64 文本。
    # Base64-encode the flat arrays. Requires one of the two flags above.
    return_flat_raw_top_logprobs_b64: bool = False
    # [略过] 候选 token 也用压平的数组返回。
    # Return output sampling masks as flat arrays plus row lengths instead of the
    # nested per-token lists, on the finished response only. Requires
    # return_sampling_mask.
    return_flat_raw_sampling_mask: bool = False
    # [略过] 同样转成 base64 文本。
    # Base64-encode those arrays. Requires return_flat_raw_sampling_mask.
    return_flat_raw_sampling_mask_b64: bool = False
    # 是否流式返回：True = 边生成边返回，False = 全部生成完再返回。
    # Whether to stream output.
    stream: bool = False
    # 是否计入指标。健康检查的请求会设成 False。
    # Whether to log metrics for this request (e.g. health_generate calls do not log metrics)
    log_metrics: bool = True
    # [略过] 是否返回模型内部的隐藏状态。
    # Whether to return hidden states
    return_hidden_states: Union[
        List[ReturnHiddenStatesMode], ReturnHiddenStatesMode
    ] = False
    # [略过] 是否返回每个 token 走了哪些 MoE 专家。
    # Whether to return captured routed experts
    return_routed_experts: bool = False
    # [略过] 从第几个 token 开始返回。
    # Absolute start position for returned routings; response covers
    # `[routed_experts_start_len, seqlen - 1)`. Must be in [0, prompt_tokens].
    # 0 = full sequence.
    routed_experts_start_len: int = 0
    # [略过] 是否返回稀疏注意力选中的位置。
    return_indexer_topk: bool = False

    # [略过] 输入的类型：单图、多图或视频。
    # The modalities of the image data [image, multi-images, video]
    modalities: Optional[List[str]] = None
    # [略过] 多轮对话的参数，用于接着上一次的内容继续生成。
    # Session info for continual prompting
    session_params: Optional[Dict[str, Any]] = None

    # 用哪个 LoRA。不用就是 None。
    # The path to the LoRA adaptors
    lora_path: Optional[Union[List[Optional[str]], str]] = None
    # LoRA 的内部编号，由分词管理器填写，用户不用管。
    # The uid of LoRA adaptors, should be initialized by tokenizer manager
    lora_id: Optional[Union[List[Optional[str]], str]] = None

    # [略过] 自定义函数，可以在采样前修改 logits。
    # Custom logit processor for advanced sampling control. Must be a serialized instance
    # of `CustomLogitProcessor` in python/sglang/srt/sampling/custom_logit_processor.py
    # Use the processor's `to_str()` method to generate the serialized string.
    custom_logit_processor: Optional[Union[List[Optional[str]], str]] = None
    # [略过] 把某些位置的词向量换成指定的内容。
    # Embedding overrides to place at specific token positions.
    # Runtime type: Optional[Union[PositionalEmbeds, List[Optional[PositionalEmbeds]]]]
    # Typed as Any to avoid Pydantic/FastAPI schema errors (PositionalEmbeds contains torch.Tensor).
    positional_embed_overrides: Any = None

    # [略过] 以下五项用于 PD 分离（阶段 13）。prefill 端的地址。
    # For disaggregated inference
    bootstrap_host: Optional[Union[List[Optional[str]], str]] = None
    # [略过] prefill 端的端口。
    bootstrap_port: Optional[Union[List[Optional[int]], int]] = None
    # [略过] 配对编号，两端靠它认出是同一个请求。
    bootstrap_room: Optional[Union[List[Optional[int]], int]] = None
    # [略过] 配对用的 key。
    bootstrap_pair_key: Optional[Union[List[Optional[str]], str]] = None
    # [略过] decode 端用几张卡做张量并行。
    decode_tp_size: Optional[Union[List[Optional[int]], int]] = None

    # 指定由哪一份 DP 副本处理。不指定就自动分配。
    # For DP routing — external router assigns a specific DP worker
    routed_dp_rank: Optional[int] = None
    # [略过] 告诉 decode 端，KV 缓存在 prefill 端的哪一份副本上。
    # For PD disagg — hint telling decode which prefill DP worker has the KV cache
    disagg_prefill_dp_rank: Optional[int] = None
    # 按 key 调度时用，默认的调度策略不看它。
    # Routing key for routing-key schedule policy
    routing_key: Optional[str] = None
    # 对话编号，只用于跟踪。
    # Conversation id used for tracking requests
    conversation_id: Optional[str] = None
    # [略过] 多个分词进程时，结果该送回哪一个。由内部填写。
    # Internal IPC endpoint of the HTTP/tokenizer worker that owns this request.
    # Used to route outputs back in multi-tokenizer mode.
    http_worker_ipc: Optional[str] = field(default=None, kw_only=True)

    # 是否为后台任务。后台任务不会因为用户断开连接而取消。
    # For background responses (OpenAI responses API)
    background: bool = False
    # 是否需要先思考再回答，只对支持思考的模型有用。
    # Require reasoning for the request (hybrid reasoning model only)
    require_reasoning: bool = False
    # 最多用多少个 token 来思考。
    # Per-request thinking budget. Requires strict thinking so the runtime can
    # enforce the limit rather than silently treating it as metadata.
    max_thinking_tokens: Optional[int] = None

    # 优先级，开启优先级调度后才有用。
    # Priority for the request
    priority: Optional[int] = None
    # 额外的缓存 key。key 不同的请求，即使 prompt 相同也不共用前缀缓存。
    # Extra cache key for caller-defined request classification.
    extra_key: Optional[Union[List[str], str]] = None

    # 禁止把这个请求的内容写进日志，用于保护隐私。
    # Whether to disallow logging for this request (e.g. due to ZDR)
    no_logs: bool = False
    # 给指标加上自定义标签。
    # For custom metric labels
    custom_labels: Optional[Dict[str, str]] = None

    # [略过] 内部使用，生成图片时返回字节。
    # (Internal) Whether to return bytes for image generation
    return_bytes: bool = False
    # [略过] 是否返回熵（模型有多不确定）。
    # Whether to return entropy
    return_entropy: bool = False
    # 是否返回 prompt 的 token id。
    # Whether to return prompt token IDs without computing logprobs
    return_prompt_token_ids: bool = False

    # [略过] 链路追踪用的外部信息。
    # Propagates trace context via Engine.generate/async_generate
    external_trace_header: Optional[Dict[str, Any]] = None
    # 收到请求的时间，不填就用当前时间。
    received_time: Optional[float] = None

    # [略过] 以下三项用于编码器分离部署。是否要等编码好的图像特征。
    # For EPD-disaggregated inference
    need_wait_for_mm_inputs: Optional[bool] = None
    # [略过] 每个编码器分到多少张图片。
    num_items_assigned: Optional[Dict[Modality, List[int]]] = None
    # [略过] 有哪些编码器。
    # Snapshot of encoder URLs at the time tokenizer-side computed
    # ``num_items_assigned``.
    encoder_urls: Optional[List[str]] = None

    # [略过] 以下四项控制图片切块。最多切几块。
    # Multimodal tiling controls (extensions)
    max_dynamic_patch: Optional[int] = None
    # [略过] 最少切几块。
    min_dynamic_patch: Optional[int] = None
    # [略过] 图片最多切几块。
    image_max_dynamic_patch: Optional[int] = None
    # [略过] 视频最多切几块。
    video_max_dynamic_patch: Optional[int] = None

    # [略过] 只有 Unlimited-OCR 模型才用。
    # For Unlimited-OCR
    images_config: Optional[dict] = None
    # [略过] 传给多模态处理器的额外参数。
    mm_processor_kwargs: Optional[dict] = None

    # [略过] 一次给多个条目打分时，条目之间的分隔位置。
    # Pre-computed delimiter indices for multi-item scoring.
    # Batch-level: List[List[int]] (one per request). After __getitem__: List[int].
    multi_item_delimiter_indices: Optional[Union[List[List[int]], List[int]]] = None

    # [略过] 从哪些 token 的位置读取打分结果。
    # Token positions for setwise pooling readout (CausalLM: label-token logprobs
    # are read AT these positions instead of the last token).
    # Batch-level: List[List[int]] (one per request). After __getitem__: List[int].
    token_indices_to_pool: Optional[Union[List[List[int]], List[int]]] = None

    # 缓存隔离标记。标记不同的请求不共用前缀缓存，可以防止不同用户之间互相影响。
    # Cache namespace used to isolate otherwise-identical prefixes.
    cache_salt: Optional[Union[List[str], str]] = None

    # [略过] 外部调度系统给 KV 缓存的提示。
    # Versioned KV-hint envelope, set by a trusted orchestrator after worker
    # selection and never by an application client. Passed through untouched to
    # the HiCache storage backends, each of which reads only the action types it
    # implements. Accepts a plain dict from HTTP/gRPC; normalization converts it
    # to KvHintsEnvelope. A hint describes one request's prefix, so a batch
    # carries one envelope per request.
    kv_hints: Optional[
        Union[List[Optional[Union[Dict, KvHintsEnvelope]]], Dict, KvHintsEnvelope]
    ] = None

    # 【干什么】重新生成请求编号，例如重试时避免与旧请求冲突。
    def regenerate_rid(self):
        """Generate a new request ID and return it."""
        # 一批请求，
        if isinstance(self.rid, list):
            # 每个都生成一个新的随机编号。
            self.rid = [uuid.uuid4().hex for _ in range(len(self.rid))]
        # 单条请求，
        else:
            # 生成一个随机编号，是 32 个字符的十六进制串。
            self.rid = uuid.uuid4().hex
        # 返回新编号。
        return self.rid

    # 【干什么】检查同一批里有没有重复的编号。
    def _validate_rid_uniqueness(self):
        """Validate that request IDs within a batch are unique."""
        # 是列表，并且去重后变短了，说明有重复。
        if isinstance(self.rid, list) and len(set(self.rid)) != len(self.rid):
            # 统计每个编号出现了几次。
            counts = Counter(self.rid)
            # 挑出出现超过一次的。
            duplicates = [rid for rid, count in counts.items() if count > 1]
            # 报错，并告诉用户是哪些重复了。
            raise ValueError(
                f"Duplicate request IDs detected within the request: {duplicates}"
            )

    # 【干什么】有没有带图像、视频或音频。
    def contains_mm_input(self) -> bool:
        # 任意一种有内容就算。
        return (
            # 图像，
            has_valid_data(self.image_data)
            # 视频，
            or has_valid_data(self.video_data)
            # 音频。
            or has_valid_data(self.audio_data)
        )

    # [略过] 把路由标签按图像、视频、音频分开。
    def mm_routing_labels_by_modality(self) -> Optional[Dict[str, List[str]]]:
        """This request's routing labels split by media type, in input order."""
        # 没有标签，
        if not self.mm_routing_labels:
            # 就返回 None。
            return None
        # grouped 放结果，start 是当前读到第几个标签。
        grouped, start = {}, 0
        # 按固定顺序处理三种类型，标签也是按这个顺序排的。
        for modality, data in (
            # 图像。
            ("image", self.image_data),
            # 视频。
            ("video", self.video_data),
            # 音频。
            ("audio", self.audio_data),
        ):
            # 这种类型有几个。
            count = _mm_input_count(data)
            # 有才处理。
            if count:
                # 切出对应数量的标签。
                # [例] 2 张图、1 段视频 → 图像取 [0:2]，视频取 [2:3]
                grouped[modality] = self.mm_routing_labels[start : start + count]
                # 往后移动。
                start += count
        # 返回分好组的标签。
        return grouped

    # 【干什么】把各种写法统一成固定格式。用户可能给一条或一批，
    # 有些参数可能没给，这个函数处理完之后，后面的代码就不用再判断了。
    # 【何时被调用】generate_request 的开头。
    def normalize_batch_and_arguments(self):
        """
        Normalize the batch size and arguments for the request.

        This method resolves various input formats and ensures all parameters
        are properly formatted as either single values or batches depending on the input.
        It also handles parallel sampling expansion and sets default values for
        unspecified parameters.

        Raises:
            ValueError: If inputs are not properly specified (e.g., none or all of
                       text, input_ids, input_embeds are provided)
        """
        # 第一步：检查输入是否合理。
        self._validate_inputs()
        # 第二步：判断是一条还是一批，记下 is_single 和 batch_size。
        self._determine_batch_size()
        # 两种会话写法只能选一种。
        if self.session_id is not None and self.session_params is not None:
            # 都给了就报错。
            raise ValueError("session_id and session_params cannot both be set.")
        # 第三步：n > 1（同一个 prompt 要多个回答）时，把单条变成一批。
        self._handle_parallel_sampling()

        # 单条请求，
        if self.is_single:
            # 补上默认值。
            self._normalize_single_inputs()
        # 一批请求，
        else:
            # 把每个参数都变成长度相同的列表。
            self._normalize_batch_inputs()

        # 最后检查编号有没有重复。
        self._validate_rid_uniqueness()

    # 【干什么】检查用户给的输入和选项有没有冲突。
    def _validate_inputs(self):
        """Validate that the input configuration is valid."""
        # 检查 prompt 的三种写法：
        if (
            # 一种都没给，
            self.text is None and self.input_ids is None and self.input_embeds is None
        ) or (
            # 或者三种全给了：
            self.text is not None
            # 文本不为空，
            and self.input_ids is not None
            # token id 不为空，并且向量也不为空。
            # [坑] 只给两种不会报错，_determine_batch_size 会优先用 text，
            #      再用 input_ids。
            and self.input_embeds is not None
        ):
            # 报错。
            raise ValueError(
                "Either text, input_ids or input_embeds should be provided."
            )
        # [略过] 以下几项检查都是关于压平格式的，默认不用。
        if (
            # 用了压平格式，
            self.return_flat_raw_top_logprobs
            # 又要给多个条目打分，两者不能一起用。
            and self.multi_item_delimiter_indices is not None
        ):
            # 报错。
            raise ValueError(
                "return_flat_raw_top_logprobs does not support multi-item "
                "scoring: delimiter-sparse top logprob rows have no contiguous "
                "position mapping."
            )
        # 压平格式只在结束时返回，不能和流式一起用。
        if self.return_flat_raw_output_top_logprobs and self.stream:
            # 报错。
            raise ValueError(
                "return_flat_raw_output_top_logprobs is only set on the finished "
                "response and does not support stream=True."
            )
        # 要求转成 base64，却没有开启任何一种压平格式。
        if self.return_flat_raw_top_logprobs_b64 and not (
            # prompt 部分的压平格式，
            self.return_flat_raw_top_logprobs
            # 或生成部分的压平格式。
            or self.return_flat_raw_output_top_logprobs
        ):
            # 报错。
            raise ValueError(
                "return_flat_raw_top_logprobs_b64 requires return_flat_raw_top_logprobs "
                "or return_flat_raw_output_top_logprobs."
            )
        # 候选 token 的压平格式同样不能和流式一起用。
        if self.return_flat_raw_sampling_mask and self.stream:
            # 报错。
            raise ValueError(
                "return_flat_raw_sampling_mask is only set on the finished response "
                "and does not support stream=True."
            )
        # 两个条件同时成立就报错：
        if (
            # 要求对候选 token 数组做 base64，
            self.return_flat_raw_sampling_mask_b64
            # 却没有开启压平格式。
            and not self.return_flat_raw_sampling_mask
        ):
            # 报错。
            raise ValueError(
                "return_flat_raw_sampling_mask_b64 requires return_flat_raw_sampling_mask."
            )

    # 【干什么】判断是一条还是一批，结果记在 is_single 和 batch_size 里。
    def _determine_batch_size(self):
        """Determine if this is a single example or a batch and the batch size."""
        # 优先看 text。
        if self.text is not None:
            # 是字符串，
            if isinstance(self.text, str):
                # 就是一条。
                self.is_single = True
                # 数量为 1。
                self.batch_size = 1
            # 是列表，
            else:
                # 就是一批。
                self.is_single = False
                # 列表有多长，就是多少条。
                self.batch_size = len(self.text)
            # 已经有文本了，忽略直接给的向量。
            self.input_embeds = None
        # 没有文本，再看 token id。
        elif self.input_ids is not None:
            # 列表是空的，
            if len(self.input_ids) == 0:
                # 看看有没有会话编号。
                # Session history may supply the entire prompt. The scheduler
                # rejects requests that are still empty after reconstruction.
                session_id = (
                    # 从会话参数里取，
                    self.session_params.get("id")
                    # 前提是给了字典，
                    if isinstance(self.session_params, dict)
                    # 否则没有。
                    else None
                )
                # 没有会话，
                if not session_id:
                    # 空输入没有意义，报错。
                    raise ValueError("input_ids cannot be empty.")
                # 有会话：历史内容可以当作 prompt，所以允许为空，算作一条。
                self.is_single = True
                # 数量为 1。
                self.batch_size = 1
            # 第一个元素是整数，例如 [1, 2, 3]，
            elif isinstance(self.input_ids[0], int):
                # 就是一条。
                self.is_single = True
                # 数量为 1。
                self.batch_size = 1
            # 第一个元素是列表，例如 [[1, 2], [3]]，
            else:
                # 就是一批。
                self.is_single = False
                # 外层有多长，就是多少条。
                self.batch_size = len(self.input_ids)
            # 忽略直接给的向量。
            self.input_embeds = None
        # 只剩下直接给向量的情况。
        else:
            # 第二层就是小数，说明是（token 数, 维度）两层，
            if isinstance(self.input_embeds[0][0], float):
                # 是一条。
                self.is_single = True
                # 数量为 1。
                self.batch_size = 1
            # 三层，
            else:
                # 是一批。
                self.is_single = False
                # 外层长度就是条数。
                self.batch_size = len(self.input_embeds)

    # [略过] 取出 beam search 的宽度，1 表示没有使用。
    def _sampling_params_beam_width(self) -> int:
        # 采样参数是一个字典，
        # 1 means not a beam request.
        if isinstance(self.sampling_params, dict):
            # 直接取；没有就当作 1。
            return self.sampling_params.get("beam_width") or 1
        # 是列表，并且不为空，
        elif isinstance(self.sampling_params, list) and self.sampling_params:
            # 看第一条的设置。
            return self.sampling_params[0].get("beam_width") or 1
        # 没有给采样参数，也就没有 beam search。
        return 1

    # [略过] 使用 beam search 时，n 表示最后返回几条结果，不需要复制请求。
    def _handle_beam_search_parallel_sampling(self) -> int:
        # 用了 beam search，
        # No fan-out for beam requests: n means "number of returned sequences".
        if self._sampling_params_beam_width() > 1:
            # 不复制。
            return 1
        # 否则按 n 来。
        return self.parallel_sample_num

    # 【干什么】处理 n > 1：同一个 prompt 要求多个回答。
    # [例] text="你好", n=3 → 变成一批，后面会复制成 3 条
    def _handle_parallel_sampling(self):
        """Handle parallel sampling parameters and adjust batch size if needed."""
        # 没给采样参数，
        # Determine parallel sample count
        if self.sampling_params is None:
            # n 就是 1。
            self.parallel_sample_num = 1
            # 不需要处理。
            return
        # 整批共用一个字典，
        # Validate before inputs are expanded n times; verify() runs too late.
        elif isinstance(self.sampling_params, dict):
            # 取出 n，并检查是不是正整数。
            self.parallel_sample_num = validate_n(self.sampling_params.get("n", 1))
        # 每条各有一个字典，
        else:  # isinstance(self.sampling_params, list):
            # 先取第一条的 n。
            self.parallel_sample_num = validate_n(self.sampling_params[0].get("n", 1))
            # 再逐条比较，
            for sampling_params in self.sampling_params:
                # 整批的 n 必须相同，
                if self.parallel_sample_num != validate_n(sampling_params.get("n", 1)):
                    # 不同就报错。
                    raise ValueError(
                        "The parallel_sample_num should be the same for all samples in sample params."
                    )

        # 使用 beam search 时会改成 1。
        self.parallel_sample_num = self._handle_beam_search_parallel_sampling()

        # n > 1，并且只有一条，
        # If using parallel sampling with a single example, convert to batch
        if self.parallel_sample_num > 1 and self.is_single:
            # 就改成一批的形式。
            self.is_single = False
            # 给了文本，
            if self.text is not None:
                # 外面包一层列表。
                self.text = [self.text]
            # 给了 token id，
            if self.input_ids is not None:
                # 包一层。
                self.input_ids = [self.input_ids]
            # 给了向量，
            if self.input_embeds is not None:
                # 包一层。
                self.input_embeds = [self.input_embeds]
            # 给了路由标签，
            if self.mm_routing_labels is not None:
                # 包一层。
                self.mm_routing_labels = [self.mm_routing_labels]
            # 图片也包一层，保证一个请求的多张图片还在一起。
            # keep each request's media and hashes together, including empty lists
            self.image_data = batch_single_media_input(self.image_data)
            # 视频。
            self.video_data = batch_single_media_input(self.video_data)
            # 音频。
            self.audio_data = batch_single_media_input(self.audio_data)
            # 图片哈希。
            self.mm_hashes = batch_single_media_input(self.mm_hashes)
            # 内容校验值。
            self.mm_content_hashes = batch_single_media_input(self.mm_content_hashes)

    # 【干什么】单条请求：给没填的参数补上默认值，并检查类型。
    def _normalize_single_inputs(self):
        """Normalize inputs for a single example."""
        # 没给采样参数，
        if self.sampling_params is None:
            # 用空字典，之后全部取默认值。
            self.sampling_params = {}
        # 给了，
        else:
            # 就复制一份，避免改动用户自己的字典。
            self.sampling_params = self.sampling_params.copy()
        # 没给编号，
        if self.rid is None:
            # 自动生成一个。
            self.rid = uuid.uuid4().hex
        # 给的不是字符串，
        elif not isinstance(self.rid, str):
            # 报错。
            raise ValueError("rid should be a string for a single request.")
        # 没说要不要 logprob，
        if self.return_logprob is None:
            # 默认不要。
            self.return_logprob = False
        # 没说从哪里开始，
        if self.logprob_start_len is None:
            # 默认 -1，只返回生成部分。
            self.logprob_start_len = -1
        # 没说要前几名，
        if self.top_logprobs_num is None:
            # 默认 0，不返回。
            self.top_logprobs_num = 0
        # 没指定要看哪些 token，
        if not self.token_ids_logprob:  # covers both None and []
            # 统一成 None。
            self.token_ids_logprob = None
        # 没说要不要候选 token，
        if self.return_sampling_mask is None:
            # 默认不要。
            self.return_sampling_mask = False
        # 这两个参数的检查方法相同，一起处理。
        for field_name in ("extra_key", "cache_salt"):
            # 取出参数值。
            value = getattr(self, field_name)
            # 给了，但不是字符串，
            if value is not None and not isinstance(value, str):
                # 报错。
                raise ValueError(
                    f"{field_name} should be a string for a single request."
                )
            # 空字符串等于没给，
            if value == "":
                # 统一成 None。
                setattr(self, field_name, None)
        # [略过] 给了路由标签，
        if self.mm_routing_labels is not None:
            # 就检查数量和长度。
            _check_mm_routing_labels(
                # 标签。
                self.mm_routing_labels,
                # 报错时显示的名字。
                "mm_routing_labels",
                # 图片、视频、音频加起来有几个。
                _mm_input_count(self.image_data, self.video_data, self.audio_data),
            )
        # [略过] 单条请求不能给一个列表。
        if isinstance(self.kv_hints, list):
            # 报错。
            raise ValueError("kv_hints should be a single envelope for one request.")
        # [略过] 把字典转换成内部格式。
        self.kv_hints = (
            # 没给就是 None。
            decode_kv_hints_envelope(self.kv_hints) if self.kv_hints else None
        )

    # 【干什么】一批请求：把每个参数都变成长度为 num 的列表。
    def _normalize_batch_inputs(self):
        """Normalize inputs for a batch of examples, including parallel sampling expansion."""
        # 每条只要一个回答，
        # Calculate expanded batch size
        if self.parallel_sample_num == 1:
            # 总数就是请求数。
            num = self.batch_size
        # 每条要多个回答，
        else:
            # 总数 = 请求数 × n。
            # [例] 2 个 prompt，n=3 → num=6
            # Expand parallel_sample_num
            num = self.batch_size * self.parallel_sample_num

        # 复制 prompt。
        # Expand input based on type
        self._expand_inputs(num)
        # 编号。
        self._normalize_rid(num)
        # 整理 LoRA。
        self._normalize_lora_paths(num)
        # 图片。必须在哈希之前处理。
        self._normalize_image_data(num)
        # 图片哈希，要用到上一步整理好的图片。
        self._normalize_mm_hashes(num)
        # 视频。
        self._normalize_video_data(num)
        # 音频。
        self._normalize_audio_data(num)
        # 路由标签，要等三种媒体都整理好才能数。
        self._normalize_mm_routing_labels(num)
        # 采样参数。
        self._normalize_sampling_params(num)
        # 水印。
        self._normalize_watermark(num)
        # logprob 相关的几个参数。
        self._normalize_logprob_params(num)
        # 隐藏状态。
        self._normalize_return_hidden_states(num)
        # 自定义 logits 处理函数。
        self._normalize_custom_logit_processor(num)
        # 额外的缓存 key。
        self._normalize_extra_key(num)
        # 缓存隔离标记。
        self._normalize_cache_salt(num)
        # KV 缓存提示。
        self._normalize_kv_hints(num)
        # PD 分离相关的几个参数。
        self._normalize_bootstrap_params(num)

    # 【干什么】把 prompt 复制 n 遍。
    # [例] ["A", "B"]，n=2 → ["A", "B", "A", "B"]，注意不是 A A B B
    def _expand_inputs(self, num):
        """Expand the main inputs (text, input_ids, input_embeds) for parallel sampling."""
        # 给的是文本，
        if self.text is not None:
            # 不是列表，
            if not isinstance(self.text, list):
                # 报错。
                raise ValueError("Text should be a list for batch processing.")
            # 整个列表重复 n 遍。
            self.text = self.text * self.parallel_sample_num
        # 给的是 token id，
        elif self.input_ids is not None:
            # 必须是列表的列表，
            if not isinstance(self.input_ids, list) or not isinstance(
                self.input_ids[0], list
            ):
                # 否则报错。
                raise ValueError(
                    "input_ids should be a list of lists for batch processing."
                )
            # 重复 n 遍。
            self.input_ids = self.input_ids * self.parallel_sample_num
        # 给的是向量，
        elif self.input_embeds is not None:
            # 不是列表，
            if not isinstance(self.input_embeds, list):
                # 报错。
                raise ValueError("input_embeds should be a list for batch processing.")
            # 重复 n 遍。
            self.input_embeds = self.input_embeds * self.parallel_sample_num

    # 【干什么】整理 LoRA 参数。
    def _normalize_lora_paths(self, num):
        """Normalize LoRA paths for batch processing."""
        # 没给就保持 None。
        if self.lora_path is not None:
            # 只给了一个，
            if isinstance(self.lora_path, str):
                # 整批共用。
                self.lora_path = [self.lora_path] * num
            # 每条各给一个，
            elif isinstance(self.lora_path, list):
                # 跟着 prompt 重复 n 遍。
                self.lora_path = self.lora_path * self.parallel_sample_num
            # 其他类型，
            else:
                # 报错。
                raise ValueError("lora_path should be a list or a string.")

    # [略过] 整理图片。最终格式：每个请求对应一个图片列表。
    def _normalize_image_data(self, num):
        """Normalize image data for batch processing."""
        # 没有图片，
        if self.image_data is None:
            # 每条都是 None。
            self.image_data = [None] * num
        # 只给了一张，
        elif not isinstance(self.image_data, list):
            # 整批共用这一张。
            # Single image, convert to list of single-image lists
            self.image_data = [[self.image_data]] * num
            # 类型都是单图。
            self.modalities = ["image"] * num
        # 给了列表，
        elif isinstance(self.image_data, list):
            # 是空的，当作没有图片。
            # Handle empty list case - treat as no images
            if len(self.image_data) == 0:
                # 每条都是 None。
                self.image_data = [None] * num
                # 处理完毕。
                return

            # 数量必须与请求数相同，
            if len(self.image_data) != self.batch_size:
                # 否则报错。
                raise ValueError(
                    "The length of image_data should be equal to the batch size."
                )

            # 记录每条是单图还是多图。
            self.modalities = []
            # 已经是列表的列表，
            if len(self.image_data) > 0 and isinstance(self.image_data[0], list):
                # 逐条查看。
                # Already a list of lists, keep as is
                for i in range(len(self.image_data)):
                    # 这一条没有图片，
                    if self.image_data[i] is None or self.image_data[i] == [None]:
                        # 类型为 None。
                        self.modalities.append(None)
                    # 有一张，
                    elif len(self.image_data[i]) == 1:
                        # 是单图。
                        self.modalities.append("image")
                    # 有多张，
                    elif len(self.image_data[i]) > 1:
                        # 是多图。
                        self.modalities.append("multi-images")
                    # 空列表，
                    else:
                        # 也算没有图片。
                        # Ensure len(self.modalities) == len(self.image_data)
                        self.modalities.append(None)
                # 跟着 prompt 重复 n 遍。
                # Expand parallel_sample_num
                self.image_data = self.image_data * self.parallel_sample_num
                # 类型也重复 n 遍。
                self.modalities = self.modalities * self.parallel_sample_num
            # 每条只有一张图，写成了一层列表。
            else:
                # 给每张图包一层列表，统一格式。
                # List of images for a batch, wrap each in a list
                wrapped_images = [[img] for img in self.image_data]
                # 重复 n 遍。
                # Expand for parallel sampling
                self.image_data = wrapped_images * self.parallel_sample_num
                # 类型都是单图。
                self.modalities = ["image"] * num

    # [略过] 整理图片哈希，让它们与图片一一对应。
    def _normalize_mm_hashes(self, num):
        """Align per-media hashes with normalized batched image inputs."""
        # 两个参数的处理方法相同。
        for field_name in ("mm_hashes", "mm_content_hashes"):
            # 取出参数值。
            hashes = getattr(self, field_name)
            # 没给，
            if hashes is None:
                # 每条都是 None。
                setattr(self, field_name, [None] * num)
                # 处理下一个参数。
                continue
            # 不是列表，
            if not isinstance(hashes, list):
                # 报错。
                raise ValueError(f"{field_name} must be a list")
            # 数量与请求数不同，
            if len(hashes) != self.batch_size:
                # 报错。
                raise ValueError(
                    f"The length of {field_name} should equal the batch size"
                )

            # 放整理好的结果。
            normalized = []
            # 逐条处理。
            for request_index, request_hashes in enumerate(hashes):
                # 这一条的图片。
                images = self.image_data[request_index]
                # 有几张。
                image_count = len(images or [])
                # 已经是列表，
                if isinstance(request_hashes, list):
                    # 直接用。
                    per_request = request_hashes
                # 只有一张图，并且只给了一个哈希，
                elif image_count == 1:
                    # 包一层列表。
                    per_request = [request_hashes]
                # 有多张图却只给了一个，
                else:
                    # 没法对应，报错。
                    raise ValueError(
                        f"{field_name}[{request_index}] must be a list with one "
                        "entry per image"
                    )
                # 哈希数量与图片数量不同，
                if len(per_request) != image_count:
                    # 报错。
                    raise ValueError(
                        f"{field_name}[{request_index}] has {len(per_request)} "
                        f"entries for {image_count} images"
                    )
                # 放进结果。
                normalized.append(per_request)
            # 重复 n 遍后写回去。
            setattr(self, field_name, normalized * self.parallel_sample_num)

    # [略过] 整理路由标签。
    def _normalize_mm_routing_labels(self, num):
        """Split batched routing labels per request and validate them.

        Runs after image, video and audio normalization: each request's
        labels are counted against its inputs of every modality.
        """
        # 取出标签。
        labels = self.mm_routing_labels
        # 没给，
        if labels is None:
            # 每条都是 None。
            self.mm_routing_labels = [None] * num
            # 处理完毕。
            return
        # 不是列表，或者数量不对，
        if not isinstance(labels, list) or len(labels) != self.batch_size:
            # 报错。
            raise ValueError(
                "mm_routing_labels must be a list with one entry per request"
            )
        # 放整理好的结果。
        normalized = []
        # 逐条处理。
        for request_index, request_labels in enumerate(labels):
            # 只给了一个字符串，
            if isinstance(request_labels, str):
                # 包一层列表。
                request_labels = [request_labels]
            # 这一条有标签，
            if request_labels is not None:
                # 检查数量和长度。
                _check_mm_routing_labels(
                    # 标签。
                    request_labels,
                    # 报错时显示的名字。
                    f"mm_routing_labels[{request_index}]",
                    # 这一条总共有几个媒体输入：
                    _mm_input_count(
                        # 图片，
                        self.image_data[request_index],
                        # 视频，
                        self.video_data[request_index],
                        # 音频。
                        self.audio_data[request_index],
                    ),
                )
            # 放进结果。
            normalized.append(request_labels)
        # 重复 n 遍后写回去。
        self.mm_routing_labels = normalized * self.parallel_sample_num

    # [略过] 整理视频。
    def _normalize_video_data(self, num):
        """Normalize video data for batch processing."""
        # 没给，
        if self.video_data is None or (
            # 或者是空列表，
            isinstance(self.video_data, list) and not self.video_data
        ):
            # 每条都是 None。
            self.video_data = [None] * num
        # 只给了一个，
        elif not isinstance(self.video_data, list):
            # 整批共用。
            self.video_data = [self.video_data] * num
        # 给了列表，
        elif isinstance(self.video_data, list):
            # 重复 n 遍。
            self.video_data = self.video_data * self.parallel_sample_num

    # [略过] 整理音频，方法与视频相同。
    def _normalize_audio_data(self, num):
        """Normalize audio data for batch processing."""
        # 没给，
        if self.audio_data is None or (
            # 或者是空列表，
            isinstance(self.audio_data, list) and not self.audio_data
        ):
            # 每条都是 None。
            self.audio_data = [None] * num
        # 只给了一个，
        elif not isinstance(self.audio_data, list):
            # 整批共用。
            self.audio_data = [self.audio_data] * num
        # 给了列表，
        elif isinstance(self.audio_data, list):
            # 重复 n 遍。
            self.audio_data = self.audio_data * self.parallel_sample_num

    # 【干什么】整理采样参数，保证每条都有自己独立的一份。
    def _normalize_sampling_params(self, num):
        """Normalize sampling parameters for batch processing."""
        # 没给，
        if self.sampling_params is None:
            # 每条一个空字典。
            # [坑] 不能写成 [{}] * num，那样所有请求共用同一个字典，改一个全都变。
            self.sampling_params = [{} for _ in range(num)]
        # 整批共用一个，
        elif isinstance(self.sampling_params, dict):
            # 给每条复制一份。
            self.sampling_params = [self.sampling_params.copy() for _ in range(num)]
        # 每条各有一个，
        else:  # Already a list
            # 重复 n 遍，再逐个复制。
            self.sampling_params = [
                # 复制这一份，
                params.copy()
                # 来自重复后的列表。
                for params in self.sampling_params * self.parallel_sample_num
            ]
        # 之前拆出来的单条缓存已经过时，删掉。
        self.__dict__.pop("_sub_obj_cache", None)

    # [略过] 整理水印设置。
    def _normalize_watermark(self, num):
        # 每条各有一个，
        if isinstance(self.watermark, list):
            # 数量不对，
            if len(self.watermark) != self.batch_size:
                # 报错。
                raise ValueError(
                    "The length of watermark should be equal to the batch size."
                )
            # 重复 n 遍。
            self.watermark = self.watermark * self.parallel_sample_num
        # 只有一个（或者没给），
        else:
            # 整批共用。
            self.watermark = [self.watermark] * num

    # 【干什么】整理请求编号。
    def _normalize_rid(self, num):
        """Normalize request IDs for batch processing."""
        # 没给，
        if self.rid is None:
            # 每条自动生成一个。
            self.rid = [uuid.uuid4().hex for _ in range(num)]
        # 只给了一个，
        elif isinstance(self.rid, str):
            # 加上序号。
            # [例] rid="abc"，3 条 → abc_0、abc_1、abc_2
            # Unpadded on purpose: clients and the Rust server rebuild `<rid>_<i>`.
            new_rids = [f"{self.rid}_{i}" for i in range(num)]
            # 写回去。
            self.rid = new_rids
        # 每条各给一个，
        elif isinstance(self.rid, list):
            # 数量不对，
            # Note: the length of rid shall be the same as the batch_size,
            # as the rid would be expanded for parallel sampling in tokenizer_manager
            if len(self.rid) != self.batch_size:
                # 报错。
                raise ValueError(
                    "The specified rids length mismatch with the batch_size for batch processing."
                )
        # 其他类型，
        else:
            # 报错。
            raise ValueError("The rid should be a string or a list of strings.")

    # 【干什么】整理与 logprob 有关的几个参数。
    def _normalize_logprob_params(self, num):
        """Normalize logprob-related parameters for batch processing."""

        # 这几个参数规则相同，所以写成一个小函数。
        # Helper function to normalize a parameter
        def normalize_param(param, default_value, param_name):
            # 没给，
            if param is None:
                # 每条都用默认值。
                return [default_value] * num
            # 只给了一个，
            elif not isinstance(param, list):
                # 整批共用。
                return [param] * num
            # 每条各有一个，
            else:
                # 又要求多个回答，
                if self.parallel_sample_num > 1:
                    # 不支持这种组合，报错。
                    raise ValueError(
                        f"Cannot use list {param_name} with parallel_sample_num > 1"
                    )
                # 直接使用。
                return param

        # 是否返回 logprob，默认不返回。
        # Normalize each logprob parameter
        self.return_logprob = normalize_param(
            self.return_logprob, False, "return_logprob"
        )
        # 从哪里开始，默认 -1（只看生成部分）。
        self.logprob_start_len = normalize_param(
            self.logprob_start_len, -1, "logprob_start_len"
        )
        # 返回前几名，默认 0。
        self.top_logprobs_num = normalize_param(
            self.top_logprobs_num, 0, "top_logprobs_num"
        )
        # 是否返回候选 token，默认不返回。
        self.return_sampling_mask = normalize_param(
            self.return_sampling_mask, False, "return_sampling_mask"
        )
        # 候选 token 概率的返回方式，默认没指定。
        self.sampling_logprobs_mode = normalize_param(
            self.sampling_logprobs_mode, None, "sampling_logprobs_mode"
        )

        # 没给，
        # Handle token_ids_logprob specially due to its nested structure
        if not self.token_ids_logprob:  # covers both None and []
            # 每条都是 None。
            self.token_ids_logprob = [None] * num
        # 只给了一个 token id，
        elif not isinstance(self.token_ids_logprob, list):
            # 变成每条一个列表。
            # [例] 5，3 条 → [[5], [5], [5]]
            self.token_ids_logprob = [[self.token_ids_logprob] for _ in range(num)]
        # 给了一层列表，表示整批共用这几个 token，
        elif not isinstance(self.token_ids_logprob[0], list):
            # 每条复制一份。
            self.token_ids_logprob = [
                # 用 deepcopy，保证各条互不影响。
                copy.deepcopy(self.token_ids_logprob) for _ in range(num)
            ]
        # 给了两层列表，又要求多个回答，
        elif self.parallel_sample_num > 1:
            # 不支持这种组合，报错。
            raise ValueError(
                "Cannot use list token_ids_logprob with parallel_sample_num > 1"
            )

    # [略过] 整理"是否返回隐藏状态"。
    def _normalize_return_hidden_states(self, num):
        """Normalize and validate per-request hidden-state return modes."""
        # 每条各有一个，
        if isinstance(self.return_hidden_states, list):
            # 数量不对，
            if len(self.return_hidden_states) != self.batch_size:
                # 报错。
                raise ValueError(
                    "The length of return_hidden_states should be equal to the batch size."
                )
            # 逐个检查，
            for mode in self.return_hidden_states:
                # 取值不合法时会在里面报错。
                get_return_hidden_states_mode(mode)
            # 重复 n 遍。
            self.return_hidden_states = (
                self.return_hidden_states * self.parallel_sample_num
            )
        # 只有一个，
        else:
            # 检查是否合法。
            get_return_hidden_states_mode(self.return_hidden_states)
            # 整批共用。
            self.return_hidden_states = [self.return_hidden_states] * num

    # [略过] 整理自定义 logits 处理函数。
    def _normalize_custom_logit_processor(self, num):
        """Normalize custom logit processor for batch processing."""
        # 没给，
        if self.custom_logit_processor is None:
            # 每条都是 None。
            self.custom_logit_processor = [None] * num
        # 只给了一个，
        elif not isinstance(self.custom_logit_processor, list):
            # 整批共用。
            self.custom_logit_processor = [self.custom_logit_processor] * num
        # 每条各有一个，又要求多个回答，
        elif self.parallel_sample_num > 1:
            # 不支持，报错。
            raise ValueError(
                "Cannot use list custom_logit_processor with parallel_sample_num > 1"
            )

    # 【干什么】整理额外的缓存 key。
    def _normalize_extra_key(self, num):
        """Normalize extra_key for batch processing."""
        # 没给，
        if self.extra_key is None:
            # 保持 None。
            return
        # 只给了一个，
        if isinstance(self.extra_key, str):
            # 空字符串当作没给。
            value = self.extra_key or None
            # 整批共用。
            self.extra_key = [value] * num
        # 每条各有一个，
        elif isinstance(self.extra_key, list):
            # 数量不对，
            if len(self.extra_key) != self.batch_size:
                # 报错。
                raise ValueError(
                    "The length of extra_key should be equal to the batch size."
                )
            # 有的不是字符串，
            if any(not isinstance(value, str) for value in self.extra_key):
                # 报错。
                raise ValueError("Every extra_key should be a string.")
            # 空字符串统一成 None。
            self.extra_key = [value or None for value in self.extra_key]
            # 重复 n 遍。
            self.extra_key = self.extra_key * self.parallel_sample_num
        # 其他类型，
        else:
            # 报错。
            raise ValueError("extra_key should be a list or a string.")

    # 【干什么】整理缓存隔离标记，规则与上面的 extra_key 完全相同。
    def _normalize_cache_salt(self, num):
        """Normalize cache_salt for batch processing."""
        # 没给，
        if self.cache_salt is None:
            # 保持 None。
            return
        # 只给了一个，
        if isinstance(self.cache_salt, str):
            # 空字符串当作没给。
            value = self.cache_salt or None
            # 整批共用。
            self.cache_salt = [value] * num
        # 每条各有一个，
        elif isinstance(self.cache_salt, list):
            # 数量不对，
            if len(self.cache_salt) != self.batch_size:
                # 报错。
                raise ValueError(
                    "The length of cache_salt should be equal to the batch size."
                )
            # 有的不是字符串，
            if any(not isinstance(value, str) for value in self.cache_salt):
                # 报错。
                raise ValueError("Every cache_salt should be a string.")
            # 空字符串统一成 None。
            self.cache_salt = [value or None for value in self.cache_salt]
            # 重复 n 遍。
            self.cache_salt = self.cache_salt * self.parallel_sample_num
        # 其他类型，
        else:
            # 报错。
            raise ValueError("cache_salt should be a list or a string.")

    # [略过] 整理 KV 缓存提示。
    def _normalize_kv_hints(self, num):
        """Normalize kv_hints for batch processing."""
        # 没给，
        if self.kv_hints is None:
            # 保持 None。
            return
        # 只给了一个，
        if isinstance(self.kv_hints, (dict, KvHintsEnvelope)):
            # 转换成内部格式，整批共用。
            self.kv_hints = [decode_kv_hints_envelope(self.kv_hints)] * num
        # 每条各有一个，
        elif isinstance(self.kv_hints, list):
            # 数量不对，
            if len(self.kv_hints) != self.batch_size:
                # 报错。
                raise ValueError(
                    "The length of kv_hints should be equal to the batch size."
                )
            # 逐个转换。
            self.kv_hints = [
                # 没给的保持 None。
                decode_kv_hints_envelope(value) if value else None
                # 遍历每一条。
                for value in self.kv_hints
            ]
            # 重复 n 遍。
            self.kv_hints = self.kv_hints * self.parallel_sample_num
        # 其他类型，
        else:
            # 报错。
            raise ValueError("kv_hints should be a list or a dict.")

    # [略过] 整理 PD 分离的五个参数，每个都是三种情况：没给、给了一个、给了列表。
    def _normalize_bootstrap_params(self, num):
        """Normalize bootstrap parameters for batch processing."""
        # prefill 端的地址。没给，
        # Normalize bootstrap_host
        if self.bootstrap_host is None:
            # 每条都是 None。
            self.bootstrap_host = [None] * num
        # 只给了一个，
        elif not isinstance(self.bootstrap_host, list):
            # 整批共用。
            self.bootstrap_host = [self.bootstrap_host] * num
        # 给了列表，
        elif isinstance(self.bootstrap_host, list):
            # 重复 n 遍。
            self.bootstrap_host = self.bootstrap_host * self.parallel_sample_num

        # 端口，规则相同。没给，
        # Normalize bootstrap_port
        if self.bootstrap_port is None:
            # 每条都是 None。
            self.bootstrap_port = [None] * num
        # 只给了一个，
        elif not isinstance(self.bootstrap_port, list):
            # 整批共用。
            self.bootstrap_port = [self.bootstrap_port] * num
        # 给了列表，
        elif isinstance(self.bootstrap_port, list):
            # 重复 n 遍。
            self.bootstrap_port = self.bootstrap_port * self.parallel_sample_num

        # 配对编号。没给，
        # Normalize bootstrap_room
        if self.bootstrap_room is None:
            # 每条都是 None。
            self.bootstrap_room = [None] * num
        # 只给了一个，
        elif not isinstance(self.bootstrap_room, list):
            # 不能共用，要依次加 1，因为每个请求的配对编号必须不同。
            # [例] 100，3 条 → 100、101、102
            self.bootstrap_room = [self.bootstrap_room + i for i in range(num)]
        # 给了列表，
        elif isinstance(self.bootstrap_room, list):
            # 重复 n 遍。
            self.bootstrap_room = self.bootstrap_room * self.parallel_sample_num

        # 配对的 key。没给，
        # Normalize bootstrap_pair_key
        if self.bootstrap_pair_key is None:
            # 每条都是 None。
            self.bootstrap_pair_key = [None] * num
        # 只给了一个，
        elif not isinstance(self.bootstrap_pair_key, list):
            # 整批共用。
            self.bootstrap_pair_key = [self.bootstrap_pair_key] * num
        # 给了列表，
        elif isinstance(self.bootstrap_pair_key, list):
            # 重复 n 遍。
            self.bootstrap_pair_key = self.bootstrap_pair_key * self.parallel_sample_num

        # decode 端的 TP 数。没给，
        # Normalize decode_tp_size
        if self.decode_tp_size is None:
            # 每条都是 None。
            self.decode_tp_size = [None] * num
        # 只给了一个，
        elif not isinstance(self.decode_tp_size, list):
            # 整批共用。
            self.decode_tp_size = [self.decode_tp_size] * num
        # 给了列表，
        elif isinstance(self.decode_tp_size, list):
            # 重复 n 遍。
            self.decode_tp_size = self.decode_tp_size * self.parallel_sample_num

    # [略过] 取出第 i 条的位置向量。
    def _get_positional_embed_overrides_item(
        self, i: int
    ) -> Optional[PositionalEmbeds]:
        """Extract the i-th item from positional_embed_overrides."""
        # 没给，
        if self.positional_embed_overrides is None:
            # 返回 None。
            return None
        # 整批共用一个，
        if isinstance(self.positional_embed_overrides, PositionalEmbeds):
            # 直接返回它。
            return self.positional_embed_overrides
        # 是列表，取第 i 个。
        return self.positional_embed_overrides[i]

    # 【干什么】让 obj[i] 可以取出一批里的第 i 条，返回一个新的单条 GenerateReqInput。
    def __getitem__(self, i):
        # 缓存放在对象自己身上，第一次使用时创建。
        # Cache sub-objects so that repeated obj[i] calls return the same instance.
        # This avoids subtle bugs where different call sites get divergent objects.
        cache = self.__dict__.setdefault("_sub_obj_cache", {})
        # 之前取过，
        if i in cache:
            # 直接返回同一个对象。
            return cache[i]
        # 新建一个单条请求。下面的参数分两类：带 [i] 的每条不同，不带的整批共用。
        sub = GenerateReqInput(
            # 第 i 条：请求编号。
            rid=self.rid[i],
            # 整批共用：会话编号。
            session_id=self.session_id,
            # 第 i 条：prompt 文本；整批都没给就是 None。
            text=self.text[i] if self.text is not None else None,
            # 第 i 条：prompt 的 token id；整批都没给就是 None。
            input_ids=self.input_ids[i] if self.input_ids is not None else None,
            # 第 i 条：直接给的输入向量；整批都没给就是 None。
            input_embeds=(
                self.input_embeds[i] if self.input_embeds is not None else None
            ),
            # 第 i 条：图片。
            image_data=self.image_data[i],
            # 第 i 条：视频。
            video_data=self.video_data[i],
            # 第 i 条：音频。
            audio_data=self.audio_data[i],
            # 第 i 条：图片哈希；整批都没给就是 None。
            mm_hashes=self.mm_hashes[i] if self.mm_hashes is not None else None,
            # 第 i 条：路由标签；整批都没给就是 None。
            mm_routing_labels=(
                self.mm_routing_labels[i]
                if self.mm_routing_labels is not None
                else None
            ),
            # 第 i 条：内容校验值；整批都没给就是 None。
            mm_content_hashes=(
                self.mm_content_hashes[i]
                if self.mm_content_hashes is not None
                else None
            ),
            # 第 i 条：采样参数。
            sampling_params=self.sampling_params[i],
            # 第 i 条：水印设置。
            watermark=self.watermark[i],
            # 第 i 条：是否返回 logprob。
            return_logprob=self.return_logprob[i],
            # 第 i 条：从哪个位置开始返回 logprob。
            logprob_start_len=self.logprob_start_len[i],
            # 第 i 条：每个位置返回前几名。
            top_logprobs_num=self.top_logprobs_num[i],
            # 第 i 条：指定要看哪些 token 的概率。
            token_ids_logprob=self.token_ids_logprob[i],
            # 第 i 条：是否返回候选 token。
            return_sampling_mask=self.return_sampling_mask[i],
            # 第 i 条：候选 token 概率的返回方式。
            sampling_logprobs_mode=self.sampling_logprobs_mode[i],
            # 整批共用：logprob 里是否带文字。
            return_text_in_logprobs=self.return_text_in_logprobs,
            # 整批共用：prompt 的 logprob 是否用压平格式。
            return_flat_raw_top_logprobs=self.return_flat_raw_top_logprobs,
            # 整批共用：输出的 logprob 是否用压平格式。
            return_flat_raw_output_top_logprobs=self.return_flat_raw_output_top_logprobs,
            # 整批共用：压平数组是否转成 base64。
            return_flat_raw_top_logprobs_b64=self.return_flat_raw_top_logprobs_b64,
            # 整批共用：候选 token 是否用压平格式。
            return_flat_raw_sampling_mask=self.return_flat_raw_sampling_mask,
            # 整批共用：候选 token 数组是否转成 base64。
            return_flat_raw_sampling_mask_b64=self.return_flat_raw_sampling_mask_b64,
            # 整批共用：是否流式返回。
            stream=self.stream,
            # 整批共用：是否计入指标。
            log_metrics=self.log_metrics,
            # 第 i 条：是否返回隐藏状态；如果不是列表，就整批共用。
            return_hidden_states=(
                self.return_hidden_states[i]
                if isinstance(self.return_hidden_states, list)
                else self.return_hidden_states
            ),
            # 整批共用：是否返回 MoE 专家选择。
            return_routed_experts=self.return_routed_experts,
            # 整批共用：专家选择从哪个位置开始返回。
            routed_experts_start_len=self.routed_experts_start_len,
            # 整批共用：是否返回稀疏注意力选中的位置。
            return_indexer_topk=self.return_indexer_topk,
            # 第 i 条：输入的类型；整批都没给就是 None。
            modalities=self.modalities[i] if self.modalities else None,
            # 整批共用：会话参数。
            session_params=self.session_params,
            # 第 i 条：LoRA 路径；整批都没给就是 None。
            lora_path=self.lora_path[i] if self.lora_path is not None else None,
            # 第 i 条：LoRA 编号；整批都没给就是 None。
            lora_id=self.lora_id[i] if self.lora_id is not None else None,
            # 第 i 条：自定义的 logits 处理函数；整批都没给就是 None。
            custom_logit_processor=(
                self.custom_logit_processor[i]
                if self.custom_logit_processor is not None
                else None
            ),
            # 整批共用：多模态处理器的额外参数。
            mm_processor_kwargs=self.mm_processor_kwargs,
            # 第 i 条：位置向量。
            positional_embed_overrides=self._get_positional_embed_overrides_item(i),
            # 第 i 条：PD 分离：prefill 端地址；整批都没给就是 None。
            # If `__getitem__` is called, these bootstrap fields must be lists.
            bootstrap_host=(
                self.bootstrap_host[i] if self.bootstrap_host is not None else None
            ),
            # 第 i 条：PD 分离：prefill 端端口；整批都没给就是 None。
            bootstrap_port=(
                self.bootstrap_port[i] if self.bootstrap_port is not None else None
            ),
            # 第 i 条：PD 分离：配对编号；整批都没给就是 None。
            bootstrap_room=(
                self.bootstrap_room[i] if self.bootstrap_room is not None else None
            ),
            # 第 i 条：PD 分离：配对的 key；整批都没给就是 None。
            bootstrap_pair_key=(
                self.bootstrap_pair_key[i]
                if self.bootstrap_pair_key is not None
                else None
            ),
            # 第 i 条：PD 分离：decode 端的 TP 数；整批都没给就是 None。
            decode_tp_size=(
                self.decode_tp_size[i] if self.decode_tp_size is not None else None
            ),
            # 整批共用：指定由哪份 DP 副本处理。
            routed_dp_rank=self.routed_dp_rank,
            # 整批共用：PD 分离：由哪份 prefill 副本处理过。
            disagg_prefill_dp_rank=self.disagg_prefill_dp_rank,
            # 整批共用：对话编号。
            conversation_id=self.conversation_id,
            # 整批共用：结果送回的地址。
            http_worker_ipc=self.http_worker_ipc,
            # 整批共用：是否需要思考。
            require_reasoning=self.require_reasoning,
            # 整批共用：思考长度上限。
            max_thinking_tokens=self.max_thinking_tokens,
            # 整批共用：优先级。
            priority=self.priority,
            # 第 i 条：额外的缓存 key；整批都没给就是 None。
            extra_key=self.extra_key[i] if self.extra_key is not None else None,
            # 第 i 条：缓存隔离标记；整批都没给就是 None。
            cache_salt=(self.cache_salt[i] if self.cache_salt is not None else None),
            # 第 i 条：KV 缓存提示；整批都没给就是 None。
            kv_hints=(self.kv_hints[i] if self.kv_hints is not None else None),
            # 整批共用：是否禁止写日志。
            no_logs=self.no_logs,
            # 整批共用：自定义指标标签。
            custom_labels=self.custom_labels,
            # 整批共用：是否返回字节。
            return_bytes=self.return_bytes,
            # 整批共用：是否返回熵。
            return_entropy=self.return_entropy,
            # 整批共用：是否返回 prompt 的 token id。
            return_prompt_token_ids=self.return_prompt_token_ids,
            # 整批共用：外部追踪信息。
            external_trace_header=self.external_trace_header,
            # 整批共用：收到请求的时间。
            received_time=self.received_time,
            # 第 i 条：多条目打分的分隔位置；整批都没给就是 None。
            multi_item_delimiter_indices=(
                self.multi_item_delimiter_indices[i]
                if self.multi_item_delimiter_indices is not None
                else None
            ),
            # 第 i 条：要读取结果的 token 位置；整批都没给就是 None。
            token_indices_to_pool=(
                self.token_indices_to_pool[i]
                if self.token_indices_to_pool is not None
                else None
            ),
        )
        # 放进缓存。
        cache[i] = sub
        # 返回这一条。
        return sub


# 【一句话】分好词的单条请求。Scheduler 收到后，据此创建内部的 Req。
# 【谁创建，活多久】TokenizerManager._tokenize_one_request 创建，
#   Scheduler 据此建好 Req 之后就用不到了。
# 【关键字段】input_ids、sampling_params、stream，以及基类里的 rid
# [对照 nano-vllm] 相当于创建 Sequence 时传入的参数。
class TokenizedGenerateReqInput(BaseReq, kw_only=True):
    # 原始 prompt 文本。用户直接给 token id 时是 None。
    input_text: Optional[Union[str, List[Union[str, List[str]]]]]
    # 分好词的 token id。用紧凑的整数数组存放，跨进程传输更快。
    # The input token ids
    input_ids: Optional[array]  # Optional[array[int]]
    # [略过] 直接给的输入向量，一般是 None。
    # The input embeds
    input_embeds: Optional[List[List[float]]]
    # 处理好的图像、视频、音频特征。纯文本时是 None。
    # The multimodal inputs
    mm_inputs: Optional[MultimodalProcessorOutput]
    # [略过] BERT 类模型的分段编号。
    token_type_ids: Optional[List[int]]
    # 采样参数，已经从字典变成了对象。
    # The sampling parameters
    sampling_params: SamplingParams
    # 是否返回每个 token 的对数概率。
    # Whether to return the logprobs
    return_logprob: bool
    # 从 prompt 的第几个 token 开始返回。-1 表示只返回生成部分。
    # If return logprobs, the start location in the prompt for returning logprobs.
    logprob_start_len: int
    # 每个位置返回概率最高的前几个 token。
    # If return logprobs, the number of top logprobs to return at each position.
    top_logprobs_num: int
    # 额外想看哪几个 token 的概率，例如 "是" 和 "否"。
    # If return logprobs, the token id to return logprob for
    token_ids_logprob: Optional[List[int]]
    # 是否流式返回：True = 边生成边返回，False = 全部生成完再返回。
    # Whether to stream output
    stream: bool
    # [略过] 是否返回每一步有哪些候选 token（经过 top_p 等筛选后剩下的）。
    # Whether to return sparse output-token support from top-k/top-p/min-p sampling.
    return_sampling_mask: bool = False
    # [略过] prompt 部分用压平的数组返回，数据量大时更快。
    # Assemble prompt top logprobs as flat arrays scheduler-side (see
    # GenerateReqInput.return_flat_raw_top_logprobs). The b64 flag stays
    # tokenizer-manager-side: the scheduler ships arrays either way.
    return_flat_raw_top_logprobs: bool = False

    # [略过] 是否返回模型内部的隐藏状态。
    # Whether to return hidden states
    return_hidden_states: ReturnHiddenStatesMode = False

    # [略过] 是否返回每个 token 走了哪些 MoE 专家。
    # Whether to return captured routed experts
    return_routed_experts: bool = False
    # [略过] 从第几个 token 开始返回。
    # See GenerateReqInput.routed_experts_start_len.
    routed_experts_start_len: int = 0
    # [略过] 是否返回稀疏注意力选中的位置。
    return_indexer_topk: bool = False

    # 同一个会话的多次请求可以用相同的编号。它只是标记，不改变 prompt。
    # Session info for continual prompting
    session_id: Optional[str] = None
    # [略过] 多轮对话的参数，已经从字典变成了对象。
    session_params: Optional[SessionParams] = None

    # LoRA 编号。None 表示只用原始模型。
    # LoRA related
    lora_id: Optional[str] = None  # None means just use the base model

    # [略过] 自定义函数，可以在采样前修改 logits。
    # Custom logit processor for advanced sampling control. Must be a serialized instance
    # of `CustomLogitProcessor` in python/sglang/srt/sampling/custom_logit_processor.py
    # Use the processor's `to_str()` method to generate the serialized string.
    custom_logit_processor: Optional[str] = None
    # [略过] 把某些位置的词向量换成指定的内容。
    # Embedding overrides to place at specific token positions.
    positional_embed_overrides: Optional[PositionalEmbeds] = None

    # [略过] 以下五项用于 PD 分离（阶段 13）。prefill 端的地址。
    # For disaggregated inference
    bootstrap_host: Optional[str] = None
    # [略过] prefill 端的端口。
    bootstrap_port: Optional[int] = None
    # [略过] 配对编号，两端靠它认出是同一个请求。
    bootstrap_room: Optional[int] = None
    # [略过] 配对用的 key。
    bootstrap_pair_key: Optional[str] = None
    # [略过] decode 端用几张卡做张量并行。
    decode_tp_size: Optional[int] = None

    # 指定由哪一份 DP 副本处理。不指定就自动分配。
    # For DP routing
    routed_dp_rank: Optional[int] = None
    # [略过] 告诉 decode 端，KV 缓存在 prefill 端的哪一份副本上。
    # For PD disagg — hint telling decode which prefill DP worker has the KV cache
    disagg_prefill_dp_rank: Optional[int] = None

    # 按 key 调度时用，默认的调度策略不看它。
    # Routing key for routing-key schedule policy
    routing_key: Optional[str] = None
    # 是否需要先思考再回答，只对支持思考的模型有用。
    # Require reasoning for the request (hybrid reasoning model only)
    require_reasoning: bool = False

    # 优先级，开启优先级调度后才有用。
    # Priority for the request
    priority: Optional[int] = None

    # 额外的缓存 key。key 不同的请求，即使 prompt 相同也不共用前缀缓存。
    # Extra cache key for caller-defined request classification.
    extra_key: Optional[str] = None

    # 禁止把这个请求的内容写进日志，用于保护隐私。
    # Whether to disallow logging for this request (e.g. due to ZDR)
    no_logs: bool = False

    # [略过] 内部使用，生成图片时返回字节。
    # (Internal) Whether to return bytes for image generation
    return_bytes: bool = False
    # [略过] 是否返回熵（模型有多不确定）。
    # Whether to return entropy
    return_entropy: bool = False

    # [略过] 以下三项用于编码器分离部署。是否要等编码好的图像特征。
    need_wait_for_mm_inputs: Optional[bool] = None
    # [略过] 每个编码器分到多少张图片。
    num_items_assigned: Optional[Dict[Modality, List[int]]] = None
    # [略过] 有哪些编码器。
    # Encoder URL snapshot frozen at tokenizer-side dispatch time so that
    # encoder_idx assignments stay consistent in the scheduler subprocess.
    # Internal IPC only.
    encoder_urls: Optional[List[str]] = None

    # [略过] 一次给多个条目打分时，条目之间的分隔位置。
    # Pre-computed delimiter indices for multi-item scoring
    multi_item_delimiter_indices: Optional[List[int]] = None

    # [略过] 从哪些 token 的位置读取打分结果。
    # Token positions for setwise pooling readout (CausalLM)
    token_indices_to_pool: Optional[List[int]] = None

    # 各个时间点的记录。先用 pickle 打包，因为它不能直接用 msgpack 序列化。
    # For observability
    # Pickled Optional[Union[APIServerReqTimeStats, DPControllerReqTimeStats]]
    time_stats: Optional[PickleWrapper] = None

    # 缓存隔离标记。标记不同的请求不共用前缀缓存，可以防止不同用户之间互相影响。
    # Cache namespace used to isolate otherwise-identical prefixes.
    cache_salt: Optional[str] = None

    # [略过] 外部调度系统给 KV 缓存的提示。
    # See GenerateReqInput.kv_hints. A defaulted tail field: the Rust server
    # stops emitting at disagg_prefill_dp_rank, so this slot decodes as None
    # from its shorter arrays.
    kv_hints: Optional[KvHintsEnvelope] = None

    # [略过] 流水线并行内部用的标记，由第一段流水线设置。
    # Internal PP control bit, set by PP0 before forwarding the request.
    # Keep tail fields append-only to preserve the positional Rust wire schema.
    pp_prefetch_ticketed: bool = False
    # [略过] 只返回选中的 token 的概率，还是返回全部候选的概率。
    # Shape of output_token_sampling_logprobs for each output token. This is a
    # defaulted tail field so older IPC senders decode as selected mode.
    sampling_logprobs_mode: SamplingLogprobsMode = "selected"
    # LoRA 的名字，记录 KV 事件时用来区分。
    # LoRA adapter name; KV events namespace this request's blocks by it.
    lora_name: Optional[str] = None
    # [略过] 给外部调度系统看的标签，不影响推理。
    # GenerateReqInput.mm_routing_labels split by media type ("image",
    # "video", "audio"). Carried for multimodal inputs assembled in the
    # scheduler (encoder disaggregation). A defaulted tail field, so older
    # IPC senders decode as None.
    mm_routing_labels: Optional[Dict[str, List[str]]] = None

    # 【干什么】发送之前，把不能用 msgpack 直接序列化的字段先打包成字节。
    def wrap_pickle_fields(self):
        # 多模态特征（含有张量）。
        self.mm_inputs = wrap_object_fields_as_pickle(self.mm_inputs)
        # 位置向量。
        self.positional_embed_overrides = wrap_object_fields_as_pickle(
            self.positional_embed_overrides
        )
        # 时间记录。
        self.time_stats = wrap_as_pickle(self.time_stats)

    # 【干什么】收到之后，把上面打包的字段还原。与 wrap_pickle_fields 一一对应。
    def unwrap_pickle_fields(self):
        # 多模态特征。
        self.mm_inputs = unwrap_object_fields_from_pickle(self.mm_inputs)
        # 位置向量。
        self.positional_embed_overrides = unwrap_object_fields_from_pickle(
            self.positional_embed_overrides
        )
        # 时间记录。
        self.time_stats = unwrap_from_pickle(self.time_stats)


# 【一句话】一批分好词的生成请求，合成一条消息发给调度器。
# 下面三个方法让它用起来像一个列表：len(x)、x[i]、for req in x。
class BatchTokenizedGenerateReqInput(BaseBatchReq, kw_only=True):
    # 这一批的所有请求。
    # The batch of tokenized requests
    # Routing for request i is batch[i].http_worker_ipc, not http_worker_ipcs[i].
    batch: List[TokenizedGenerateReqInput]

    # len(x)：有几条请求。
    def __len__(self):
        # 直接返回列表的长度。
        return len(self.batch)

    # x[i]：取第 i 条。
    def __getitem__(self, i):
        # 从列表里取。
        return self.batch[i]

    # for req in x：逐条遍历。
    def __iter__(self):
        # 交给列表。
        return iter(self.batch)


# 【一句话】用户的"向量请求"，和 GenerateReqInput 对应。
# 【谁创建，活多久】Engine.encode 或 HTTP 接口创建，请求结束后丢弃。
# 区别：不生成 token，只要模型最后的向量，所以没有 logprob、流式等字段。
@dataclass
class EmbeddingReqInput:
    # 请求编号。不填就自动生成；一批请求只填一个时，会加上序号。
    # Request ID(s). If omitted, generated during normalization. For batch
    # requests, a string is expanded to per-item IDs using it as a prefix.
    rid: Optional[Union[str, List[str]]] = field(default=None, kw_only=True)
    # 文本。一条、一批，或重排序用的（问题，文档）对。
    # The input prompt. It can be a single prompt or a batch of prompts.
    text: Optional[Union[List[List[str]], List[str], str]] = None
    # 直接给 token id，和 text 二选一。
    # The token ids for text; one can either specify text or input_ids.
    input_ids: Optional[Union[List[List[int]], List[int]]] = None
    # 为了和生成请求保持一致而保留，不使用。
    # Dummy input embeds for compatibility
    input_embeds: Optional[Union[List[List[List[float]]], List[List[float]]]] = None
    # 图片，可以是文件名、网址或 base64。
    # The image input. It can be an image instance, file name, URL, or base64 encoded string.
    # Can be formatted as:
    # - Single image for a single request
    # - List of images (one per request in a batch)
    # - List of lists of images (multiple images per request)
    # See also python/sglang/srt/utils.py:load_image for more details.
    image_data: Optional[MultimodalDataInputFormat] = None
    # 视频，格式同上。
    # The video input. Like image data, it can be a file name, a url, or base64 encoded string.
    video_data: Optional[MultimodalDataInputFormat] = None
    # 音频，格式同上。
    # The audio input. Like image data, it can be a file name, a url, or base64 encoded string.
    audio_data: Optional[MultimodalDataInputFormat] = None
    # [略过] 占位 token 的 id。
    # Placeholder token ID used to locate embedding override positions in input token IDs.
    embed_override_token_id: Optional[int] = None
    # [略过] 要替换到占位 token 位置的向量。
    # Unresolved embedding overrides: per-input list of tensors.
    # Position resolution happens in the tokenizer manager after tokenization.
    # Shape: [num_inputs][num_replacements] where each entry is a torch.Tensor of [hidden_size].
    # Per-input entry may be None when only some inputs in a batch need overrides.
    # Runtime type: Optional[List[Optional[List[torch.Tensor]]]]
    # Typed as Any to avoid Pydantic/FastAPI schema errors (contains torch.Tensor).
    embed_overrides: Any = None
    # 向量请求不采样。这里只会用到 max_new_tokens=0。
    # Dummy sampling params for compatibility
    sampling_params: Optional[Union[List[Dict[str, Any]], Dict[str, Any]]] = None
    # 是否计入指标。健康检查的请求会设成 False。
    # Whether to log metrics for this request (e.g. health_generate calls do not log metrics)
    log_metrics: bool = True
    # [略过] 输入的类型：单图、多图或视频。
    # The modalities of the image data [image, multi-images, video]
    modalities: Optional[List[str]] = None
    # 是否是重排序请求。
    # For cross-encoder requests
    is_cross_encoder_request: bool = False
    # 用哪个 LoRA。不用就是 None。
    # The path to the LoRA adaptors
    lora_path: Optional[Union[List[Optional[str]], str]] = None
    # 内部编号，由 TokenizerManager 生成。
    # The uid of LoRA adaptors, should be initialized by tokenizer manager
    lora_id: Optional[Union[List[Optional[str]], str]] = None
    # [略过] 已经算好位置的替换向量。
    # Resolved embedding overrides with positions (set by tokenizer manager or score mixin).
    # Runtime type: Optional[Union[PositionalEmbeds, List[Optional[PositionalEmbeds]]]]
    positional_embed_overrides: Any = None
    # 按 key 调度时用，默认的调度策略不看它。
    # Routing key for routing-key schedule policy
    routing_key: Optional[str] = None
    # [略过] 多个分词进程时，结果该送回哪一个。由内部填写。
    # Internal IPC endpoint of the HTTP/tokenizer worker that owns this request.
    # Used to route outputs back in multi-tokenizer mode.
    http_worker_ipc: Optional[str] = field(default=None, kw_only=True)

    # 是否为后台任务。后台任务不会因为用户断开连接而取消。
    # For background responses (OpenAI responses API)
    background: bool = False

    # 优先级，开启优先级调度后才有用。
    # Priority for the request
    priority: Optional[int] = None

    # 只保留向量的前多少维。
    # The number of dimensions the resulting output embeddings should have. It is applicable for Matryoshka Embeddings.
    dimensions: Optional[int] = None
    # 返回格式：浮点数列表（默认）或张量。
    # "float" (default / None) returns list[float]; "tensor" returns the raw
    # torch.Tensor at the engine's native compute dtype.
    encoding_format: Optional[str] = None
    # 是否返回池化后的隐藏状态。
    # Whether to return pooled hidden states (pre-head transformer output)
    return_pooled_hidden_states: bool = False
    # 是否返回 prompt 的 token id。
    # Whether to return prompt token IDs without computing logprobs
    return_prompt_token_ids: bool = False

    # [略过] 链路追踪用的外部信息。
    # Propagates trace context via Engine.encode/async_encode
    external_trace_header: Optional[Dict[str, Any]] = None
    # 收到请求的时间，不填就用当前时间。
    received_time: Optional[float] = None

    # [略过] 一次给多个条目打分时，条目之间的分隔位置。
    # Pre-computed delimiter indices for multi-item scoring.
    # Batch-level: List[List[int]] (one per request). After __getitem__: List[int].
    multi_item_delimiter_indices: Optional[Union[List[List[int]], List[int]]] = None

    # [略过] 从哪些 token 的位置读取打分结果。
    # Token positions the pooler reads out AT (head / hidden states), instead of
    # the default LAST/CLS pooling. Generic multi-position primitive (setwise
    # scoring today). Unlike MIS, pooling is AT the position (no delimiter - 1).
    # Batch-level: List[List[int]] (one per request). After __getitem__: List[int].
    token_indices_to_pool: Optional[Union[List[List[int]], List[int]]] = None

    # [略过] 决策类模型要打分的片段。
    # Question and option spans that a Clef checkpoint's joint schema head
    # scores, as packed by layers.joint_schema_head.pack_decision_layout.
    # Batch-level: List[List[int]] (one per request). After __getitem__: List[int].
    decision_layout: Optional[Union[List[List[int]], List[int]]] = None

    # 【干什么】换一个新的请求编号。
    def regenerate_rid(self):
        """Generate a new request ID and return it."""
        # 是一批。
        if isinstance(self.rid, list):
            # 每条换一个新的。
            self.rid = [uuid.uuid4().hex for _ in range(len(self.rid))]
        # 是单条。
        else:
            # 换一个新的。
            self.rid = uuid.uuid4().hex
        # 返回新编号。
        return self.rid

    # 【干什么】检查一批里的编号有没有重复。重复的话，结果回来时分不清是谁的。
    def _validate_rid_uniqueness(self):
        """Validate that request IDs within a batch are unique."""
        # 去重后数量变少了，说明有重复。
        if isinstance(self.rid, list) and len(set(self.rid)) != len(self.rid):
            # 统计每个编号出现几次。
            counts = Counter(self.rid)
            # 找出出现多次的。
            duplicates = [rid for rid, count in counts.items() if count > 1]
            # 报错并列出来。
            raise ValueError(
                f"Duplicate request IDs detected within the request: {duplicates}"
            )

    # 【干什么】检查输入，算出有几条请求，补上默认值。
    # 和 GenerateReqInput 的同名方法做的事一样，只是字段少一些。
    # 流程：检查有没有输入 → 判断单条还是一批 → 补上编号和采样参数
    def normalize_batch_and_arguments(self):
        # 什么输入都没有。
        # at least one of text, input_ids, image, video, or audio should be provided
        if (
            self.text is None
            and self.input_ids is None
            and self.image_data is None
            and self.video_data is None
            and self.audio_data is None
        ):
            # 报错。
            raise ValueError(
                "At least one of text, input_ids, image, video, or audio should be provided"
            )

        # 文本和 token id 都给了。
        # text and input_ids cannot be provided at the same time
        if self.text is not None and self.input_ids is not None:
            # 报错，不知道该用哪个。
            raise ValueError("text and input_ids cannot be provided at the same time")

        # 先设初值：几条请求。
        # Derive the batch size
        self.batch_size = 0
        # 先设初值：是不是单条。
        self.is_single = True

        # 给了文本。
        # check the batch size of text
        if self.text is not None:
            # 是列表，说明是一批。
            if isinstance(self.text, list):
                # 列表多长就是几条。
                self.batch_size = len(self.text)
                # 不是单条。
                self.is_single = False
            # 是一个字符串。
            else:
                # 一条。
                self.batch_size = 1
        # 给了 token id。
        elif self.input_ids is not None:
            # 里面还是列表，说明是一批。
            if isinstance(self.input_ids[0], list):
                # 列表多长就是几条。
                self.batch_size = len(self.input_ids)
                # 不是单条。
                self.is_single = False
            # 是一串数字。
            else:
                # 一条。
                self.batch_size = 1
        # 只给了图片或音视频。
        else:
            # 取出第一个不为空的。
            # Without text, a flat media list is one request carrying all items
            # (the HF processor reading); only a list of per-request lists is a batch.
            media = next(
                data
                for data in (self.image_data, self.video_data, self.audio_data)
                if data is not None
            )
            # [坑] 只有"列表的列表"才算一批。[图1, 图2] 是一条请求带两张图。
            if (
                isinstance(media, list)
                and len(media) > 0
                and all(isinstance(item, list) for item in media)
            ):
                # 外层多长就是几条。
                self.batch_size = len(media)
                # 不是单条。
                self.is_single = False
            # 其余情况。
            else:
                # 一条。
                self.batch_size = 1
                # 是单条。
                self.is_single = True

        # 是一批。
        if not self.is_single:
            # 检查图片等的数量是否对得上。
            self._validate_mm_batch_lengths()

        # 单条：补默认值。
        # Fill in default arguments
        if self.is_single:
            # 没有编号。
            if self.rid is None:
                # 自动生成。
                self.rid = uuid.uuid4().hex
            # 编号不是字符串。
            elif not isinstance(self.rid, str):
                # 报错。
                raise ValueError("rid should be a string for a single request.")
            # 没有采样参数。
            if self.sampling_params is None:
                # 用空字典。
                self.sampling_params = {}
            # 有采样参数。
            else:
                # 复制一份，不修改用户传进来的字典。
                self.sampling_params = self.sampling_params.copy()
            # 不生成任何 token。
            self.sampling_params["max_new_tokens"] = 0
        # 一批：补默认值。
        else:
            # 没有编号。
            if self.rid is None:
                # 每条生成一个。
                self.rid = [uuid.uuid4().hex for _ in range(self.batch_size)]
            # 只给了一个编号。
            elif isinstance(self.rid, str):
                # 加上序号，每条一个。
                self.rid = expand_base_rid(self.rid, self.batch_size)
            # 给了列表。
            else:
                # 确认确实是列表。
                assert isinstance(self.rid, list), "The rid should be a list."

            # 没有采样参数。
            if self.sampling_params is None:
                # 每条一个空字典。
                self.sampling_params = [{} for _ in range(self.batch_size)]
            # 只给了一份。
            elif isinstance(self.sampling_params, dict):
                # 每条复制一份。
                self.sampling_params = [
                    self.sampling_params.copy() for _ in range(self.batch_size)
                ]
            # 每条都给了。
            else:
                # 各自复制一份。
                self.sampling_params = [
                    params.copy() for params in self.sampling_params
                ]
            # 逐条处理。
            for i in range(self.batch_size):
                # 不生成任何 token。
                self.sampling_params[i]["max_new_tokens"] = 0

            # LoRA 也变成每条一个。
            self._normalize_lora_paths(self.batch_size)

        # 清掉以前拆分好的子请求，因为内容可能变了。
        self.__dict__.pop("_sub_obj_cache", None)
        # 检查编号有没有重复。
        self._validate_rid_uniqueness()

    # 【干什么】一批请求时，检查图片等列表的长度是否等于请求数。
    def _validate_mm_batch_lengths(self):
        # 依次检查三种类型。
        # A scalar media item is broadcast to every request; a list is per-request.
        for field_name, data in (
            ("image_data", self.image_data),
            ("video_data", self.video_data),
            ("audio_data", self.audio_data),
        ):
            # 是列表，但长度不对。
            if isinstance(data, list) and len(data) != self.batch_size:
                # 报错。
                raise ValueError(
                    f"{field_name} has {len(data)} entries but the batch has "
                    f"{self.batch_size} requests; pass one entry (or None) per request."
                )

    # 【干什么】把 LoRA 变成"每条请求一个"的列表。
    def _normalize_lora_paths(self, num):
        """Normalize LoRA paths for batch processing."""
        # 用了 LoRA。
        if self.lora_path is not None:
            # 只给了一个。
            if isinstance(self.lora_path, str):
                # 所有请求都用它。
                self.lora_path = [self.lora_path] * num
            # 给了列表。
            elif isinstance(self.lora_path, list):
                # 长度不对。
                if len(self.lora_path) != num:
                    # 报错。
                    raise ValueError(
                        f"lora_path list length ({len(self.lora_path)}) must match batch size ({num})"
                    )
            # 其他类型。
            else:
                # 报错。
                raise ValueError("lora_path should be a list or a string.")

    # 【干什么】有没有图片、视频或音频。
    def contains_mm_input(self) -> bool:
        # 有任意一种就是 True。
        return (
            has_valid_data(self.image_data)
            or has_valid_data(self.video_data)
            or has_valid_data(self.audio_data)
        )

    # [略过] 【干什么】取出第 i 条请求的替换向量。
    def _get_positional_embed_overrides_item(
        # 第几条。
        self, i: int
    ) -> Optional[PositionalEmbeds]:
        """Extract the i-th item from positional_embed_overrides."""
        # 没有。
        if self.positional_embed_overrides is None:
            # 返回 None。
            return None
        # 整批共用一份。
        if isinstance(self.positional_embed_overrides, PositionalEmbeds):
            # 返回这一份。
            return self.positional_embed_overrides
        # 每条一份，取第 i 份。
        return self.positional_embed_overrides[i]

    # 【干什么】obj[i]：从一批里拆出第 i 条，变成独立的请求。
    # [坑] 拆出来的对象会存起来，保证每次 obj[i] 都是同一个。
    #      因为别处会往上面写东西（例如 lora_id），每次新建就会丢失。
    def __getitem__(self, i):
        # 取出存放子请求的字典，第一次时新建。
        # Cache sub-objects so that repeated obj[i] calls return the same instance.
        cache = self.__dict__.setdefault("_sub_obj_cache", {})
        # 以前拆过。
        if i in cache:
            # 直接返回。
            return cache[i]

        # 图片：是列表就取第 i 项，否则所有请求共用。
        # Lengths were checked in _validate_mm_batch_lengths; scalars broadcast.
        image_item = (
            self.image_data[i] if isinstance(self.image_data, list) else self.image_data
        )
        # 视频，同样处理。
        video_item = (
            self.video_data[i] if isinstance(self.video_data, list) else self.video_data
        )
        # 音频，同样处理。
        audio_item = (
            self.audio_data[i] if isinstance(self.audio_data, list) else self.audio_data
        )

        # 重排序请求。
        if self.is_cross_encoder_request:
            # 创建单条请求。每条共用的字段直接照搬，每条不同的字段取第 i 项。
            sub = EmbeddingReqInput(
                rid=self.rid[i],
                text=[self.text[i]] if self.text is not None else None,
                sampling_params=self.sampling_params[i],
                is_cross_encoder_request=True,
                lora_path=self.lora_path[i] if self.lora_path is not None else None,
                lora_id=self.lora_id[i] if self.lora_id is not None else None,
                positional_embed_overrides=self._get_positional_embed_overrides_item(i),
                http_worker_ipc=self.http_worker_ipc,
                priority=self.priority,
                return_pooled_hidden_states=self.return_pooled_hidden_states,
                return_prompt_token_ids=self.return_prompt_token_ids,
                encoding_format=self.encoding_format,
                multi_item_delimiter_indices=(
                    self.multi_item_delimiter_indices[i]
                    if self.multi_item_delimiter_indices is not None
                    else None
                ),
                token_indices_to_pool=(
                    self.token_indices_to_pool[i]
                    if self.token_indices_to_pool is not None
                    else None
                ),
            )
        # 普通向量请求。
        else:
            # 创建单条请求，规则同上，字段多一些。
            sub = EmbeddingReqInput(
                rid=self.rid[i],
                text=self.text[i] if self.text is not None else None,
                input_ids=self.input_ids[i] if self.input_ids is not None else None,
                image_data=image_item,
                video_data=video_item,
                audio_data=audio_item,
                embed_override_token_id=self.embed_override_token_id,
                embed_overrides=(
                    self.embed_overrides[i]
                    if self.embed_overrides is not None
                    else None
                ),
                sampling_params=self.sampling_params[i],
                lora_path=self.lora_path[i] if self.lora_path is not None else None,
                lora_id=self.lora_id[i] if self.lora_id is not None else None,
                positional_embed_overrides=self._get_positional_embed_overrides_item(i),
                http_worker_ipc=self.http_worker_ipc,
                priority=self.priority,
                dimensions=self.dimensions,
                encoding_format=self.encoding_format,
                return_pooled_hidden_states=self.return_pooled_hidden_states,
                return_prompt_token_ids=self.return_prompt_token_ids,
                external_trace_header=self.external_trace_header,
                received_time=self.received_time,
                multi_item_delimiter_indices=(
                    self.multi_item_delimiter_indices[i]
                    if self.multi_item_delimiter_indices is not None
                    else None
                ),
                token_indices_to_pool=(
                    self.token_indices_to_pool[i]
                    if self.token_indices_to_pool is not None
                    else None
                ),
                decision_layout=(
                    self.decision_layout[i]
                    if self.decision_layout is not None
                    else None
                ),
            )
        # 存起来。
        cache[i] = sub
        # 返回。
        return sub


# 【一句话】分好词的向量请求，由主进程发给调度器。
# 【谁创建，活多久】_create_tokenized_object 创建，调度器收到后转成 Req。
class TokenizedEmbeddingReqInput(BaseReq, kw_only=True):
    # 原文。
    input_text: Optional[Union[str, List[Union[str, List[str]]]]]
    # token id，64 位整数数组。
    # The input token ids
    input_ids: Optional[array]  # array[int]
    # 处理好的图片等输入。
    # The multimodal inputs
    mm_inputs: Optional[MultimodalProcessorOutput]
    # 句子编号，区分问题和文档。
    # The token type ids
    token_type_ids: Optional[List[int]]
    # 采样参数，只会用到 max_new_tokens=0。
    # Dummy sampling params for compatibility
    sampling_params: SamplingParams
    # LoRA 的内部编号，None 表示用原模型。
    # LoRA related
    lora_id: Optional[str] = None  # None means just use the base model
    # [略过] 替换用的向量和位置。
    # Embedding overrides to place at specific token positions.
    positional_embed_overrides: Optional[PositionalEmbeds] = None
    # 指定由哪一份 DP 副本处理。不指定就自动分配。
    # For DP routing
    routed_dp_rank: Optional[int] = None
    # 优先级，开启优先级调度后才有用。
    # Priority for the request
    priority: Optional[int] = None
    # 只保留向量的前多少维。
    # The number of dimensions the resulting output embeddings should have. It is applicable for Matryoshka Embeddings.
    dimensions: Optional[int] = None
    # 返回格式。
    # Encoding format for the returned embedding. See EmbeddingReqInput.
    encoding_format: Optional[str] = None
    # 是否返回池化后的隐藏状态。
    # Whether to return pooled hidden states (pre-head transformer output)
    return_pooled_hidden_states: bool = False
    # [略过] 一次给多个条目打分时，条目之间的分隔位置。
    # Pre-computed delimiter indices for multi-item scoring
    multi_item_delimiter_indices: Optional[List[int]] = None
    # [略过] 从哪些 token 的位置读取打分结果。
    # Token positions for setwise pooling readout
    token_indices_to_pool: Optional[List[int]] = None
    # [略过] 决策类模型要打分的片段。
    # Question and option spans for a joint schema head
    decision_layout: Optional[List[int]] = None
    # 各个时间点的统计。
    # For observability
    # Pickled Optional[Union[APIServerReqTimeStats, DPControllerReqTimeStats]]
    time_stats: Optional[PickleWrapper] = None
    # LoRA 的名字。
    # LoRA adapter name; KV events namespace this request's blocks by it.
    lora_name: Optional[str] = None

    # 【干什么】发送前，把 msgpack 传不了的字段转成字节。默认用 pickle 传输，
    # 什么也不做。
    def wrap_pickle_fields(self):
        # 图片等输入。
        self.mm_inputs = wrap_object_fields_as_pickle(self.mm_inputs)
        # 替换用的向量。
        self.positional_embed_overrides = wrap_object_fields_as_pickle(
            self.positional_embed_overrides
        )
        # 时间统计。
        self.time_stats = wrap_as_pickle(self.time_stats)

    # 【干什么】收到后还原，和上一个函数相反。
    def unwrap_pickle_fields(self):
        # 图片等输入。
        self.mm_inputs = unwrap_object_fields_from_pickle(self.mm_inputs)
        # 替换用的向量。
        self.positional_embed_overrides = unwrap_object_fields_from_pickle(
            self.positional_embed_overrides
        )
        # 时间统计。
        self.time_stats = unwrap_from_pickle(self.time_stats)


# 【一句话】一批分好词的向量请求，合成一条消息发出。
class BatchTokenizedEmbeddingReqInput(BaseBatchReq, kw_only=True):
    # 这一批的所有请求。
    # The batch of tokenized embedding requests
    # Routing for request i is batch[i].http_worker_ipc, not http_worker_ipcs[i].
    batch: List[TokenizedEmbeddingReqInput]

    # len(x)：有几条请求。
    def __len__(self):
        # 直接返回列表的长度。
        return len(self.batch)

    # x[i]：取第 i 条。
    def __getitem__(self, i):
        # 从列表里取。
        return self.batch[i]

    # for req in x：逐条遍历。
    def __iter__(self):
        # 交给列表。
        return iter(self.batch)


TokenLogprobValues = Optional[List[Optional[List[Optional[float]]]]]
TokenLogprobIndices = Optional[List[Optional[List[Optional[int]]]]]
TopLogprobValues = Optional[List[Optional[List[Optional[List[float]]]]]]
TopLogprobIndices = Optional[List[Optional[List[Optional[List[int]]]]]]
TokenIdsLogprobValues = Optional[List[Optional[List[Optional[List[float]]]]]]
TokenIdsLogprobIndices = Optional[List[Optional[List[Optional[List[int]]]]]]
HiddenStateChunk = List[Optional[Union[float, List[float]]]]
# A row is one vector for return_hidden_states="last", else a list of chunks.
OutputHiddenStates = Optional[
    List[Optional[List[Optional[Union[float, HiddenStateChunk]]]]]
]
CachedTokensDetails = Dict[str, Union[int, str]]
# Serialized form of BaseFinishReason.to_json() — all values are primitives.
FinishReasonDict = Dict[str, Optional[Union[str, int, List[int]]]]


# 【干什么】一条请求的统计数据。这些值很少变化，所以不是每次都发，省掉传输开销。
class RequestOutputStats(
    msgspec.Struct, frozen=True, kw_only=True, array_like=True, gc=False
):
    """A request's output values that change only at a few points. Sent on its
    first output, its first after each retraction, and its finished row; a value
    that changes at any other time shows only on the finished output."""

    # 输入有多少个 token。
    prompt_tokens: int
    # 其中多少个命中了前缀缓存，不用重新计算。
    cached_tokens: int
    # [略过] 命中的缓存分别来自哪一级（显存、内存等）。
    cached_tokens_details: Optional[CachedTokensDetails]
    # 被撤回过几次（显存不够时，退回等待队列）。
    retraction_count: int
    # 图片占了多少个 token。
    image_tokens: int
    # 音频占了多少个 token。
    audio_tokens: int
    # 视频占了多少个 token。
    video_tokens: int
    # 调度器记录的各个时间点。没开指标统计时是 None。
    # None when metrics are off, for embedding, or when the request's own are off.
    time_stats: Optional[SchedulerOutputTimeStats]


# 【干什么】检查"每个位置前 k 名"的数据能不能压平，返回（开头空了几行，k）。
# [例] [None, [a,b], [c,d]] → (1, 2)：开头 1 行是空的，之后每行 2 个
def flat_top_logprobs_layout(
    # 每个位置的概率，以及期望的 k。
    top_logprobs_val: List[Optional[List[float]]], top_logprobs_num: int
) -> Tuple[int, int]:
    """(null_prefix, k) of nested per-position top logprob rows in the flat format.

    Raises ValueError when the rows are not representable by (shape,
    null_prefix): interior nulls or ragged k, e.g. multi-item scoring.
    """
    # 一共几行。
    num_rows = len(top_logprobs_val)
    # 开头有几行是空的。
    null_prefix = 0
    # 从头数，直到遇到有内容的一行。
    while null_prefix < num_rows and not top_logprobs_val[null_prefix]:
        # 加 1。
        null_prefix += 1
    # 去掉开头的空行。
    val_rows = top_logprobs_val[null_prefix:]
    # 以第一行的长度为准；没有任何内容时用期望值。
    k = len(val_rows[0]) if val_rows else top_logprobs_num
    # 检查剩下的每一行。
    for offset, row in enumerate(val_rows):
        # 中间有空行，或者长度不一样，就没法用一个形状来描述。
        if row is None or len(row) != k:
            # 报错。
            raise ValueError(
                "Flat top logprobs require rectangular rows with nulls only in "
                f"the leading prefix; row {null_prefix + offset} "
                f"has {None if row is None else len(row)} entries (expected {k})."
            )
    # 返回。
    return null_prefix, k


# 【干什么】把嵌套列表变成二维 numpy 数组。
def build_flat_top_logprobs_arrays(
    # 每个位置的概率。
    top_logprobs_val: List[Optional[List[float]]],
    # 每个位置的 token id。
    top_logprobs_idx: List[Optional[List[int]]],
    # 每个位置有几名。
    top_logprobs_num: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Convert nested per-position top logprob rows (prompt or output) into
    the flat arrays of the flat raw top logprob response format.

    Returns (float32 values [rows, k], int32 token ids [rows, k],
    null_prefix). The leading null rows are counted into null_prefix and
    excluded from the arrays; see `flat_top_logprobs_layout` for the rows
    that raise ValueError.
    """
    # 先检查能不能压平。
    null_prefix, k = flat_top_logprobs_layout(top_logprobs_val, top_logprobs_num)
    # 概率：去掉开头的空行。
    val_rows = top_logprobs_val[null_prefix:]
    # token id：去掉同样多的行。
    idx_rows = top_logprobs_idx[null_prefix:]
    # 变成数组。reshape 保证没有数据时形状也是 (0, k)。
    val_arr = np.asarray(val_rows, dtype=np.float32).reshape(len(val_rows), k)
    # 同上。
    idx_arr = np.asarray(idx_rows, dtype=np.int32).reshape(len(idx_rows), k)
    # 返回两个数组，以及空了几行。
    return val_arr, idx_arr, null_prefix


# 【一句话】调度器某一步的输出：一批请求各自新生成的 token id。
# 【谁创建，活多久】Scheduler 的 output_streamer 创建，发给 Detokenizer，用完即弃。
# 【关键字段】各列表按"行"对齐，第 i 行都属于第 i 个请求
#   rids              （基类）每行是哪个请求
#   finished_reasons  None 表示还没结束
# [例] 两个请求，A 新增 2 个 token，B 新增 1 个。拼平存放，省去嵌套列表的开销：
#        rids               = ["A", "B"]
#        output_ids_flat    = [11, 12, 21]
#        output_ids_offsets = [0, 2, 3]      → A 取 [0:2]，B 取 [2:3]
# [坑] 只有新增部分，不是全部输出。不是每生成一个 token 就发：
#      非流式请求隔很多步才发一次。
class BatchTokenIDOutput(BaseBatchReq, kw_only=True):
    # http_worker_ipcs: by row, the route the row carries, else None to use its
    # stored DetokenizeHeader's. Every row carries one under OutputSink.TOKENIZER,
    # finished rows under DETOKENIZER, none under RUST; the field is None when no
    # row carries one, except on an idle TOKENIZER batch, which sends [].

    # 每个请求的结束原因。None 表示还没结束。
    # The finish reason
    finished_reasons: List[Optional[FinishReasonDict]]
    # 所有请求新增的 token，首尾相连放在一个数组里。
    # All rows' new output ids in row order; row i's are
    # output_ids_flat[output_ids_offsets[i] : output_ids_offsets[i + 1]]
    # (see row_output_ids).
    output_ids_flat: array  # array[int]
    # 每个请求在上面数组里的起止位置，长度比请求数多 1。
    output_ids_offsets: List[int]
    # 每个请求的解码参数，只有第一条输出才带，其余是 None。
    # By row, the request's DetokenizeHeader on its first output, else None;
    # the whole field is None when no row carries one.
    detokenize_headers: Optional[List[Optional[DetokenizeHeader]]] = None

    # 每个请求用于思考的 token 数。
    # Token counts
    reasoning_tokens: List[int]
    # 每个请求到目前为止总共生成了多少个 token。不是本次新增数，所以能用来检查漏收。
    completion_tokens: List[int]

    # 以下是 logprob，没有要求时为空。prompt 部分每个 token 的概率值。
    # Logprobs
    input_token_logprobs_val: TokenLogprobValues
    # 与上一行对应的 token id。
    input_token_logprobs_idx: TokenLogprobIndices
    # 生成部分每个 token 的概率值。
    output_token_logprobs_val: TokenLogprobValues
    # 与上一行对应的 token id。
    output_token_logprobs_idx: TokenLogprobIndices
    # prompt 部分，每个位置概率最高的几个 token 的概率值。
    input_top_logprobs_val: TopLogprobValues
    # 与上一行对应的 token id。
    input_top_logprobs_idx: TopLogprobIndices
    # 生成部分，每个位置概率最高的几个 token 的概率值。
    output_top_logprobs_val: TopLogprobValues
    # 与上一行对应的 token id。
    output_top_logprobs_idx: TopLogprobIndices
    # prompt 部分，用户指定的那几个 token 的概率值。
    input_token_ids_logprobs_val: TokenIdsLogprobValues
    # 与上一行对应的 token id。
    input_token_ids_logprobs_idx: TokenIdsLogprobIndices
    # 生成部分，用户指定的那几个 token 的概率值。
    output_token_ids_logprobs_val: TokenIdsLogprobValues
    # 与上一行对应的 token id。
    output_token_ids_logprobs_idx: TokenIdsLogprobIndices
    # [略过] 每个请求的熵，数值越大表示模型越不确定。
    output_token_entropy_val: Optional[List[Optional[float]]]
    # [略过] 每一步有哪些候选 token。
    output_token_sampling_mask: Optional[List[Optional[SamplingMaskChunk]]]

    # [略过] 模型内部的隐藏状态，用户要求时才有。
    # Hidden states
    output_hidden_states: OutputHiddenStates

    # [略过] 每个 token 走了哪些 MoE 专家。
    # Per-request routed experts (input + output tokens), shape
    # (token, layer, top_k). DetokenizerManager encodes to base64 into
    # BatchStrOutput; on the skip_tokenizer_init path the scheduler sends this
    # straight to TokenizerManager, which encodes on demand.
    routed_experts: Optional[List[Optional[torch.Tensor]]]

    # [略过] 稀疏注意力选中了哪些位置。
    indexer_topk: Optional[List[Optional[torch.Tensor]]]

    # [略过] 图像等占位 token 在 prompt 里的起始位置。
    # The information of placeholder tokens (e.g., image token)
    # idx is the index of the token in the prompt after expansion.
    # val is the length of padded tokens after expansion.
    placeholder_tokens_idx: Optional[List[Optional[List[int]]]]
    # [略过] 每段占位 token 有多长。
    placeholder_tokens_val: Optional[List[Optional[List[int]]]]

    # [略过] beam search 的结果；普通请求是 None。
    # Per-item beam carrier; None entries are non-beam items in a mixed
    # batch (the whole field is None when the batch has no beam item).
    beam_search_output: Optional[List[Optional[BeamSearchOutput]]] = None

    # [略过] 每一段输出用的是哪个版本的权重。强化学习中会边推理边换权重。
    weight_versions: Optional[List[Optional[WeightVersionSpans]]] = None
    # [略过] PD 分离时，prefill 端用的权重版本。
    prefill_weight_versions: Optional[List[Optional[WeightVersionSpans]]] = None

    # [略过] 采样时用的是训练到第几步的权重。
    # The trainer step id. Used to know which step's weights are used for sampling.
    token_steps: Optional[List[List[int]]] = None

    # [略过] 自定义附加信息，用 pickle 打包。
    # Customized info
    customized_info: Optional[PickleWrapper] = None
    # 每个请求由哪一份 DP 副本处理。没开 DP 时是 None。
    # DP rank of the scheduler that processed each request
    dp_ranks: Optional[List[Optional[int]]] = None

    # 每个请求的统计信息，例如命中了多少缓存。只在第一条输出、被撤回后的第一条、
    # 最后一条里带。
    # Per row: the request's stats when due (see RequestOutputStats), else
    # None; None when no row carries any.
    request_stats: Optional[List[Optional[RequestOutputStats]]] = None

    # [略过] 仅 Rust 服务模式：prompt 的 token 数。
    # Rust server mode only: per-step header columns of
    # `RustServer.push_generation`; None otherwise.
    prompt_tokens: Optional[List[int]] = None
    # [略过] 仅 Rust 服务模式：命中缓存的 token 数。
    cached_tokens: Optional[List[int]] = None
    # [略过] 仅 Rust 服务模式：图像占的 token 数。
    image_tokens: Optional[List[int]] = None
    # [略过] 仅 Rust 服务模式：音频占的 token 数。
    audio_tokens: Optional[List[int]] = None
    # [略过] 仅 Rust 服务模式：视频占的 token 数。
    video_tokens: Optional[List[int]] = None

    # 投机解码：目标模型验证了多少次。没开投机解码时，下面几项都没有意义。
    # Verify count: number of verification forward passes
    spec_verify_ct: Optional[List[int]] = None
    # 投机解码：总共有多少个草稿 token 被接受。
    # Accepted drafts
    spec_num_correct_drafts: Optional[List[int]] = None
    # [略过] 投机解码：各步的 block accept 长度之和，个别算法才用。
    spec_num_block_accept_tokens: Optional[List[int]] = None
    # [略过] 投机解码：各步的长度上限之和，个别算法才用。
    spec_num_cap_tokens: Optional[List[int]] = None
    # 投机解码：第 k 项 = 有多少步恰好接受了 k 个草稿 token。
    # Acceptance histogram
    spec_correct_drafts_histogram: Optional[List[List[int]]] = None
    # [略过] 投机解码：第 k 项 = 有多少步的长度上限是 k。
    spec_cap_lens_histogram: Optional[List[List[int]]] = None

    # [略过] prompt 部分前几名的概率值，用压平的数组存放，传输更快。
    # Scheduler-side flat assembly of prompt top logprobs for requests with
    # return_flat_raw_top_logprobs: float32 / int32 [rows, k] arrays plus the
    # leading-null count (see build_flat_top_logprobs_arrays). For such
    # requests the nested input_top_logprobs_val/idx entry is empty. None when
    # no request in the batch uses the flat format.
    input_top_logprobs_val_flat: Optional[List[Optional[np.ndarray]]] = None
    # [略过] 与上一行对应的 token id。
    input_top_logprobs_idx_flat: Optional[List[Optional[np.ndarray]]] = None
    # [略过] 开头有几个位置没有概率值，例如第一个 token。
    input_top_logprobs_flat_null_prefix: Optional[List[Optional[int]]] = None


# 【干什么】通知 detokenizer 忘掉一条请求。
# 请求在排队时就被取消，不会再有"最后一段输出"，要单独通知它清理。
class DetokenizeReleaseReq(BaseReq, kw_only=True):
    """Drops the detokenizer's state of a request that ended outside the output
    stream; sent on the output socket, so it follows the request's last row."""


# 【一句话】BatchTokenIDOutput 加上解码后的文本。
# 【关键字段】output_strs[i] 是第 i 个请求新增的文本，可能是空字符串
#   （例如一个汉字只到了一半）。其余字段大多原样照抄。
class BatchStrOutput(BaseBatchReq, kw_only=True):
    # 每个请求的结束原因。None 表示还没结束。
    # The finish reason
    finished_reasons: List[Optional[FinishReasonDict]]
    # 每个请求这次新增的文本。
    # The output decoded strings
    output_strs: List[str]
    # 所有请求新增的 token，首尾相连放在一个数组里。
    # See BatchTokenIDOutput.output_ids_flat.
    output_ids_flat: array  # array[int]
    # 每个请求在上面数组里的起止位置，长度比请求数多 1。
    output_ids_offsets: List[int]

    # 每个请求到目前为止总共生成了多少个 token。不是本次新增数，所以能用来检查漏收。
    # Token counts
    completion_tokens: List[int]
    # 每个请求用于思考的 token 数。
    reasoning_tokens: List[int]

    # 以下是 logprob，没有要求时为空。prompt 部分每个 token 的概率值。
    # Logprobs
    input_token_logprobs_val: TokenLogprobValues
    # 与上一行对应的 token id。
    input_token_logprobs_idx: TokenLogprobIndices
    # 生成部分每个 token 的概率值。
    output_token_logprobs_val: TokenLogprobValues
    # 与上一行对应的 token id。
    output_token_logprobs_idx: TokenLogprobIndices
    # prompt 部分，每个位置概率最高的几个 token 的概率值。
    input_top_logprobs_val: TopLogprobValues
    # 与上一行对应的 token id。
    input_top_logprobs_idx: TopLogprobIndices
    # 生成部分，每个位置概率最高的几个 token 的概率值。
    output_top_logprobs_val: TopLogprobValues
    # 与上一行对应的 token id。
    output_top_logprobs_idx: TopLogprobIndices
    # prompt 部分，用户指定的那几个 token 的概率值。
    input_token_ids_logprobs_val: TokenIdsLogprobValues
    # 与上一行对应的 token id。
    input_token_ids_logprobs_idx: TokenIdsLogprobIndices
    # 生成部分，用户指定的那几个 token 的概率值。
    output_token_ids_logprobs_val: TokenIdsLogprobValues
    # 与上一行对应的 token id。
    output_token_ids_logprobs_idx: TokenIdsLogprobIndices
    # [略过] 每个请求的熵，数值越大表示模型越不确定。
    output_token_entropy_val: Optional[List[Optional[float]]]
    # [略过] 每一步有哪些候选 token。
    output_token_sampling_mask: Optional[List[Optional[SamplingMaskChunk]]]

    # [略过] 模型内部的隐藏状态，用户要求时才有。
    # Hidden states
    output_hidden_states: OutputHiddenStates

    # [略过] MoE 专家信息，已经转成 base64 文本。
    # Per-request routed experts, base64-encoded by DetokenizerManager off the
    # tokenizer hot path. Underlying tensor shape is (token, layer, top_k);
    # see BatchTokenIDOutput.routed_experts.
    routed_experts: Optional[List[Optional[str]]]

    # [略过] 稀疏注意力选中的位置，已经转成 base64 文本。
    indexer_topk: Optional[List[Optional[str]]]

    # [略过] 图像等占位 token 在 prompt 里的起始位置。
    # The information of placeholder tokens (e.g., image token)
    # idx is the index of the token in the prompt after expansion.
    # val is the length of padded tokens after expansion.
    placeholder_tokens_idx: Optional[List[Optional[List[int]]]]
    # [略过] 每段占位 token 有多长。
    placeholder_tokens_val: Optional[List[Optional[List[int]]]]

    # [略过] beam search 的结果；普通请求是 None。
    # Per-item beam carrier; None entries are non-beam items in a mixed
    # batch (the whole field is None when the batch has no beam item).
    beam_search_output: Optional[List[Optional[BeamSearchOutput]]] = None

    # [略过] 每一段输出用的是哪个版本的权重。强化学习中会边推理边换权重。
    weight_versions: Optional[List[Optional[WeightVersionSpans]]] = None
    # [略过] PD 分离时，prefill 端用的权重版本。
    prefill_weight_versions: Optional[List[Optional[WeightVersionSpans]]] = None

    # [略过] 采样时用的是训练到第几步的权重。
    # The trainer step id. Used to know which step's weights are used for sampling.
    token_steps: Optional[List[List[int]]] = None

    # [略过] 自定义附加信息，用 pickle 打包。
    # Customized info
    customized_info: Optional[PickleWrapper] = None
    # 每个请求由哪一份 DP 副本处理。没开 DP 时是 None。
    # DP rank of the scheduler that processed each request
    dp_ranks: Optional[List[Optional[int]]] = None

    # 每个请求的统计信息，例如命中了多少缓存。只在第一条输出、被撤回后的第一条、
    # 最后一条里带。
    # See BatchTokenIDOutput.request_stats.
    request_stats: Optional[List[Optional[RequestOutputStats]]] = None

    # 投机解码：目标模型验证了多少次。没开投机解码时，下面几项都没有意义。
    # Verify count: number of verification forward passes
    spec_verify_ct: Optional[List[int]] = None
    # 投机解码：总共有多少个草稿 token 被接受。
    # Accepted drafts
    spec_num_correct_drafts: Optional[List[int]] = None
    # [略过] 投机解码：各步的 block accept 长度之和，个别算法才用。
    spec_num_block_accept_tokens: Optional[List[int]] = None
    # [略过] 投机解码：各步的长度上限之和，个别算法才用。
    spec_num_cap_tokens: Optional[List[int]] = None
    # 投机解码：第 k 项 = 有多少步恰好接受了 k 个草稿 token。
    # Acceptance histogram
    spec_correct_drafts_histogram: Optional[List[List[int]]] = None
    # [略过] 投机解码：第 k 项 = 有多少步的长度上限是 k。
    spec_cap_lens_histogram: Optional[List[List[int]]] = None

    # [略过] prompt 部分前几名的概率值，用压平的数组存放，传输更快。
    # Detokenizer pass-through for the scheduler-side flat prompt top logprob
    # arrays; see BatchTokenIDOutput.input_top_logprobs_val_flat.
    input_top_logprobs_val_flat: Optional[List[Optional[np.ndarray]]] = None
    # [略过] 与上一行对应的 token id。
    input_top_logprobs_idx_flat: Optional[List[Optional[np.ndarray]]] = None
    # [略过] 开头有几个位置没有概率值，例如第一个 token。
    input_top_logprobs_flat_null_prefix: Optional[List[Optional[int]]] = None


# 【干什么】取出第 i 个请求这次新增的 token。
def row_output_ids(output: Union[BatchTokenIDOutput, BatchStrOutput], i: int) -> array:
    """Row i's new output ids, sliced from the batch's flat column."""
    # 起止位置表。
    offsets = output.output_ids_offsets
    # 切出自己的那一段。
    # [例] flat=[11,12,21]，offsets=[0,2,3] → i=0 得 [11,12]，i=1 得 [21]
    return output.output_ids_flat[offsets[i] : offsets[i + 1]]


# 【干什么】把多条请求的 token id 接成一个长数组，再用另一个列表记录每条的边界。
# [例] [[5,6],[7]] → 数组 [5,6,7]，边界 [0,2,3]
#      第 i 条 = 数组[边界[i] : 边界[i+1]]
# 为什么：一个大数组比很多小列表传输得快。
def flatten_output_ids(rows: Iterable[Sequence[int]]) -> Tuple[array, List[int]]:
    """The (output_ids_flat, output_ids_offsets) columns of rows of output ids."""
    # 64 位整数数组。
    flat = array("q")
    # 边界从 0 开始。
    offsets = [0]
    # 逐条处理。
    for ids in rows:
        # 接到末尾。
        flat.extend(ids)
        # 现在的长度，就是下一条的起点。
        offsets.append(len(flat))
    # 返回。
    return flat, offsets


# 【一句话】一批向量请求的结果，由调度器发出，经过 detokenizer 转给主进程。
class BatchEmbeddingOutput(BaseBatchReq, kw_only=True):
    # 每条请求的结束原因。
    # The finish reason
    finished_reasons: List[Optional[FinishReasonDict]]
    # 每条请求的向量。也可能是一个分数（重排序），或稀疏向量（字典）。
    # The output embedding
    embeddings: List[Union[List[Union[float, List[float]]], Dict[int, float], float]]
    # 用张量格式返回时放在这里。
    # Tensor-format embeddings use a separate typed field because msgspec does not
    # allow a custom type such as torch.Tensor in a union with other value types.
    tensor_embeddings: Optional[List[Optional[torch.Tensor]]] = None
    # 每条请求的统计数据。
    # Each request is output once, so every row carries its stats.
    request_stats: List[RequestOutputStats]
    # [略过] 占位 token 的位置。
    # Placeholder token info
    placeholder_tokens_idx: Optional[List[Optional[List[int]]]]
    # [略过] 占位 token 的值。
    placeholder_tokens_val: Optional[List[Optional[List[int]]]]

    # [略过] 池化后的隐藏状态。形状都相同时叠成一个张量，传输更快。
    # Optional pooled hidden states (pre-head transformer output).
    # Two IPC formats, disambiguated by len vs len(rids):
    #   Stacked:     [stacked_tensor(N, ...)] — len 1, reduces pickle overhead
    #   Non-stacked: [t0, t1, ..., tN]       — len N, when shapes differ or None entries exist
    pooled_hidden_states: Optional[List[Optional[torch.Tensor]]] = None


# [略过] 清空 HiCache（多级缓存，阶段 13）。
# 从这里往下都是控制命令，基本成对出现：XxxReqInput 是命令，XxxReqOutput 是回复。
# 第一遍不用逐个看，用到时再查。
class ClearHiCacheReqInput(BaseReq, kw_only=True):
    # 没有额外的字段。
    pass


# [略过] 上面命令的回复。
class ClearHiCacheReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool


# 清空前缀缓存（radix tree）。
class FlushCacheReqInput(BaseReq, kw_only=True):
    # 最多等多少秒。有请求在运行时不能清空，可以等一会儿。
    timeout_s: Optional[float] = None


# 清空前缀缓存的回复。
class FlushCacheReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str = ""


# [略过] 给投机解码添加外部语料，用来猜后面的 token。
class AddExternalCorpusReqInput(BaseReq, kw_only=True):
    # 语料的编号。
    corpus_id: Optional[str] = None
    # 从哪个文件读取。
    file_path: Optional[str] = None
    # 或者直接给文本。
    documents: Optional[List[str]] = None
    # 或者直接给 token id。
    token_chunks: Optional[List[List[int]]] = None


# [略过] 添加语料的回复。
class AddExternalCorpusReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 语料的编号。
    corpus_id: str = ""
    # 说明文字，失败时写原因。
    message: str = ""
    # 加载了多少个 token。
    loaded_token_count: int = 0


# [略过] 删除外部语料。
class RemoveExternalCorpusReqInput(BaseReq, kw_only=True):
    # 语料的编号。
    corpus_id: str


# [略过] 删除语料的回复。
class RemoveExternalCorpusReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str = ""


# [略过] 列出所有外部语料。
class ListExternalCorporaReqInput(BaseReq, kw_only=True):
    # 没有额外的字段。
    pass


# [略过] 列出语料的回复。
class ListExternalCorporaReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 每份语料有多少个 token。
    corpus_token_counts: Dict[str, int] = msgspec.field(default_factory=dict)
    # 说明文字，失败时写原因。
    message: str = ""


# [略过] 运行中接上 HiCache 的外部存储。
class AttachHiCacheStorageReqInput(BaseReq, kw_only=True):
    """Dynamically attach (enable) HiCache storage backend at runtime.

    Note: `hicache_storage_backend_extra_config_json` is a JSON string. It may contain both:
    - backend-specific configs (e.g., mooncake master address)
    - prefetch-related knobs (prefetch_threshold, prefetch_timeout_*, hicache_storage_pass_prefix_keys)
    """

    # 用哪种存储。
    hicache_storage_backend: str
    # 存储的额外配置，JSON 格式。
    hicache_storage_backend_extra_config_json: Optional[str] = None
    # 什么时候提前把缓存读进来。
    hicache_storage_prefetch_policy: Optional[str] = None
    # 什么时候把缓存写出去。
    hicache_write_policy: Optional[str] = None


# [略过] 接上外部存储的回复。
class AttachHiCacheStorageReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str = ""


# [略过] 运行中断开 HiCache 的外部存储。
class DetachHiCacheStorageReqInput(BaseReq, kw_only=True):
    """Dynamically detach (disable) HiCache storage backend at runtime."""

    # 没有额外的字段。
    pass


# [略过] 断开外部存储的回复。
class DetachHiCacheStorageReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str = ""


# 暂停生成。三种方式的区别：
# [图]            请求怎么办        KV 缓存怎么办
#     abort      全部取消          释放
#     in_place   停在原地          保留，继续时接着用
#     retract    退回等待队列      释放，继续时重新计算
class PauseGenerationReqInput(BaseReq, kw_only=True):
    """
    Note that the PauseGenerationRequests is only supported in SGLang Server.
    abort: Abort and return all requests currently being processed.

    in_place: Pause the scheduler's event_loop from performing inference;
            only non-inference requests (e.g., control commands) will be handled.
            The requests in the engine will be paused and stay in the event_loop,
            then continue generation after continue_generation with the old kv cache.
            Note: In 'inplace' mode, flush_cache will fail if there are any requests
            in the running_batch.

    retract: Pause the scheduler's event loop from performing inference;
            only non-inference requests will be handled, and all currently running
            requests will be retracted back to the waiting_queue.
            Note: The KV cache can be flushed in this mode and will be automatically
            recomputed after continue_generation.
    """

    # 暂停方式，默认取消所有请求。
    mode: Literal["abort", "retract", "in_place"] = "abort"


# 恢复生成。
class ContinueGenerationReqInput(BaseReq, kw_only=True):
    # 是否把 PyTorch 暂存的空闲显存还给系统。
    # Call torch.cuda.empty_cache() before un-pausing. Returns blocks
    # cached by the PyTorch allocator (left over from transient allocs
    # during post-weight-update processing) back to the driver before
    # inference resumes, with no race against active streams. Set to
    # False to skip the empty_cache call.
    torch_empty_cache: bool = True


# [略过] 多个 tokenizer 进程时，每个进程启动后向转发器报到。
class TokenizerWorkerRegistrationReq(BaseReq, kw_only=True):
    """Sent by each tokenizer worker on startup to register its IPC name with the router."""

    # 本进程的接收地址。
    worker_ipc_name: str


# [略过] 转发器通知所有 tokenizer 进程：现在暂停，或现在继续。
class PauseContinueBroadcastReq(BaseReq, kw_only=True):
    """Broadcast from router to all workers to set is_pause state."""

    # True 是暂停，False 是继续。
    is_pause: bool


# 从磁盘加载新权重。
# 下面几组命令都是更新权重，区别只在权重从哪里来：
#   FromDisk 磁盘；FromDistributed 训练进程的显卡；FromTensor 直接给张量
class UpdateWeightFromDiskReqInput(BaseReq, kw_only=True):
    # 新权重所在的目录。
    # The model path with the new weights
    model_path: str
    # 权重的格式。
    # The format to load the weights
    load_format: Optional[str] = None
    # 更新前是否先取消所有请求。
    # Whether to abort all requests before updating weights
    abort_all_requests: bool = False
    # 新权重的版本号，之后的结果里会带上它。
    # Optional: Update weight version along with weights
    weight_version: Optional[str] = None
    # 是否异步更新。
    # Whether to update weights asynchronously
    is_async: bool = False
    # 是否把 PyTorch 暂存的空闲显存还给系统。
    # Whether to call torch.cuda.empty_cache() during flush
    torch_empty_cache: bool = False
    # 更新后是否继续保持暂停。
    # Whether to keep the scheduler paused after weight update
    keep_pause: bool = False
    # 更新后是否重新录制 CUDA graph。
    # Whether to recapture cuda graph after weight update
    recapture_cuda_graph: bool = False
    # 训练到第几步，用来记录结果是用哪一步的权重生成的。
    # The trainer step id. Used to know which step's weights are used for sampling.
    token_step: int = 0
    # 更新后是否清空前缀缓存。旧缓存是用旧权重算的。
    # Whether to flush the cache after updating weights
    flush_cache: bool = True
    # [略过] 权重的说明信息。
    # Tensor metadata from the JSON request body, so it is already msgpack-native.
    manifest: Optional[Dict[str, Any]] = None


# 从磁盘加载权重的回复。
class UpdateWeightFromDiskReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str
    # 更新期间有多少条请求处于暂停状态。
    # Number of paused requests during weight sync.
    num_paused_requests: int = 0


# 通过通信组，从训练进程的显卡接收权重。
# 消息里只有名字、类型和形状；真正的数据在显卡之间直接传。
class UpdateWeightsFromDistributedReqInput(BaseReq, kw_only=True):
    # 要更新的参数名。
    names: List[str]
    # 每个参数的数据类型。
    dtypes: List[str]
    # 每个参数的形状。
    shapes: List[List[int]]
    # 通信组的名字。
    # The group name
    group_name: str = "weight_update_group"
    # 更新后是否清空前缀缓存。旧缓存是用旧权重算的。
    # Whether to flush the cache after updating weights
    flush_cache: bool = True
    # 更新前是否先取消所有请求。
    # Whether to abort all requests before updating weights
    abort_all_requests: bool = False
    # 新权重的版本号，之后的结果里会带上它。
    # Optional: Update weight version along with weights
    weight_version: Optional[str] = None
    # 权重的格式。
    # Optional format specification for loading
    load_format: Optional[str] = None
    # 更新主模型、投机解码的草稿模型，还是都更新。
    # which runners the op applies to
    selector: Literal["target", "draft", "all"] = "all"
    # 是否把 PyTorch 暂存的空闲显存还给系统。
    # Whether to call torch.cuda.empty_cache() during flush
    torch_empty_cache: bool = False


# 上面命令的回复。
class UpdateWeightsFromDistributedReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str


# 直接给出张量来更新权重。
class UpdateWeightsFromTensorReqInput(BaseReq, kw_only=True):
    """Internal IPC request for updating model weights from serialized tensors."""

    # 转成字节的权重，每张卡一份。HTTP 传来的是 base64 文本，会自动解码。
    # Serialized named tensors, normalized to raw MultiprocessingSerializer
    # bytes before scheduler IPC. Python Engine callers construct this field
    # with bytes directly. FastAPI HTTP callers send base64 strings because JSON
    # has no bytes type; the Annotated Base64Bytes marker is used only by the
    # msgspec-to-Pydantic schema for the HTTP protocol to decode those strings.
    serialized_named_tensors: Annotated[List[bytes], Base64Bytes()]
    # 权重的格式。
    # Optional format specification for loading
    load_format: Optional[str] = None
    # 更新后是否清空前缀缓存。旧缓存是用旧权重算的。
    # Whether to flush the cache after updating weights
    flush_cache: bool = True
    # 更新前是否先取消所有请求。
    # Whether to abort all requests before updating weights
    abort_all_requests: bool = False
    # 新权重的版本号，之后的结果里会带上它。
    # Optional: Update weight version along with weights
    weight_version: Optional[str] = None
    # 更新主模型、投机解码的草稿模型，还是都更新。
    # which runners the op applies to
    selector: Literal["target", "draft", "all"] = "all"
    # 是否把 PyTorch 暂存的空闲显存还给系统。
    # Whether to call torch.cuda.empty_cache() during flush
    torch_empty_cache: bool = False


# 上面命令的回复。
class UpdateWeightsFromTensorReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str


# [略过] 建立通信组，把权重发给另一个引擎实例。
class InitWeightsSendGroupForRemoteInstanceReqInput(BaseReq, kw_only=True):
    # 主节点的地址。
    # The master address
    master_address: str
    # 每张卡用的端口。
    # The ports for each rank's communication group
    ports: str
    # 自己在通信组里的编号。
    # The rank in the communication group
    group_rank: int
    # 通信组里一共多少张卡。
    # The world size
    world_size: int
    # 通信组的名字。
    # The group name
    group_name: str = "weight_send_group"
    # 通信方式，NVIDIA 显卡用 nccl。
    # The backend
    backend: str = "nccl"


# [略过] 从 checkpoint-engine 接收权重。
# Now UpdateWeightsFromIPCReqInput and UpdateWeightsFromIPCReqOutput
# are only used by Checkpoint Engine (https://github.com/MoonshotAI/checkpoint-engine)
class UpdateWeightsFromIPCReqInput(BaseReq, kw_only=True):
    # 每张卡（用 UUID 区分）对应的连接地址。
    # ZMQ socket paths for each device UUID
    zmq_handles: Dict[str, str]
    # 更新后是否清空前缀缓存。旧缓存是用旧权重算的。
    # Whether to flush cache after weight update
    flush_cache: bool = True
    # 新权重的版本号，之后的结果里会带上它。
    # Optional: Update weight version along with weights
    weight_version: Optional[str] = None
    # 是否把 PyTorch 暂存的空闲显存还给系统。
    # Whether to call torch.cuda.empty_cache() during flush
    torch_empty_cache: bool = False


# [略过] 上面命令的回复。
class UpdateWeightsFromIPCReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str


# [略过] 建立"发送权重"通信组的回复。
class InitWeightsSendGroupForRemoteInstanceReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str


# [略过] 把权重发给另一个引擎实例。
class SendWeightsToRemoteInstanceReqInput(BaseReq, kw_only=True):
    # 主节点的地址。
    # The master address
    master_address: str
    # 每张卡用的端口。
    # The ports for each rank's communication group
    ports: str
    # 通信组的名字。
    # The group name
    group_name: str = "weight_send_group"


# [略过] 发送权重的回复。
class SendWeightsToRemoteInstanceReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str


# [略过] 更新 MoE 专家权重的备份。
class UpdateExpertBackupReq(BaseReq, kw_only=True):
    # 没有额外的字段。
    pass


# [略过] 一份专家权重在内存备份里的位置。
class ExpertWeightPointer(msgspec.Struct, kw_only=True, array_like=True):
    # 内存地址。
    # One expert weight's pointer + byte length in the DRAM backup buffer.
    # array_like: the map has tens of thousands of entries, so positional
    # encoding drops the repeated field names from the wire.
    weight_ptr: int
    # 多少字节。
    byte_size: int


# [略过] 告诉对方专家权重备份在内存的什么位置。
class BackupDramReq(BaseReq, kw_only=True):
    # 第几张卡。
    rank: int
    # 权重名 → 内存位置。
    weight_pointer_map: Dict[str, ExpertWeightPointer]
    # 传输会话的编号。
    session_id: str
    # 缓冲区一共多大。
    buffer_size: int


# 建立"接收新权重"的通信组。更新权重之前先做这一步。
class InitWeightsUpdateGroupReqInput(BaseReq, kw_only=True):
    # 主节点的地址。
    # The master address
    master_address: str
    # 主节点的端口。
    # The master port
    master_port: int
    # 推理侧的卡从第几号开始排。
    # The rank offset
    rank_offset: int
    # 通信组里一共多少张卡。
    # The world size
    world_size: int
    # 通信组的名字。
    # The group name
    group_name: str = "weight_update_group"
    # 通信方式，NVIDIA 显卡用 nccl。
    # The backend
    backend: str = "nccl"


# 建立通信组的回复。
class InitWeightsUpdateGroupReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str


# 销毁通信组。
class DestroyWeightsUpdateGroupReqInput(BaseReq, kw_only=True):
    # 通信组的名字。
    group_name: str = "weight_update_group"


# 销毁通信组的回复。
class DestroyWeightsUpdateGroupReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str


# 只修改权重的版本号，不改权重本身。
class UpdateWeightVersionReqInput(BaseReq, kw_only=True):
    # 新的版本号。
    # The new weight version
    new_version: str
    # 修改前是否先取消所有请求。
    # Whether to abort all running requests before updating
    abort_all_requests: bool = True


# 修改版本号的回复。
class UpdateWeightVersionReqOutput(BaseReq, kw_only=True):
    # 没有额外的字段。
    pass


# 按名字读取一个权重，用来检查更新是否生效。
class GetWeightsByNameReqInput(BaseReq, kw_only=True):
    # 参数名。
    name: str
    # 最多返回多少个数。
    truncate_size: int = 100


# 读取权重的回复。
class GetWeightsByNameReqOutput(BaseReq, kw_only=True):
    # 参数的内容。
    # A flat List[float] or a per-row List[List[float]]. The union is on the
    # element: Union[List[float], List[List[float]]] is invalid msgspec.
    parameter: Optional[List[Union[float, List[float]]]]


# 临时让出显存，例如让给训练用。
class ReleaseMemoryOccupationReqInput(BaseReq, kw_only=True):
    # 只处理哪些部分："weights" 或 "kv_cache"，不填就是全部。
    # Optional tags to identify the memory region, which is primarily used for RL
    # Currently we only support `weights` and `kv_cache`
    tags: Optional[List[str]] = None


# 让出显存的回复。
class ReleaseMemoryOccupationReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str


# 把让出的显存要回来。
class ResumeMemoryOccupationReqInput(BaseReq, kw_only=True):
    # 只处理哪些部分："weights" 或 "kv_cache"，不填就是全部。
    # Optional tags to identify the memory region, which is primarily used for RL
    # Currently we only support `weights` and `kv_cache`
    tags: Optional[List[str]] = None


# 要回显存的回复。
class ResumeMemoryOccupationReqOutput(BaseReq, kw_only=True):
    # 没有额外的字段。
    pass


# 开始一次权重更新。
class BeginWeightUpdateReqInput(BaseReq, kw_only=True):
    """Open a weight-update session: restore in-place-packed weights so new ones can load."""

    # 更新主模型、投机解码的草稿模型，还是都更新。
    selector: Literal["target", "draft", "all"] = "all"


# 开始更新的回复。
class BeginWeightUpdateReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str


# 结束这次权重更新。
class EndWeightUpdateReqInput(BaseReq, kw_only=True):
    """Close the weight-update session opened by BeginWeightUpdateReqInput."""


# 结束更新的回复。
class EndWeightUpdateReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str


# [略过] 用硬件平台自己的传输方式接收权重。
class PluginWeightUpdateReqInput(BaseReq, kw_only=True):
    """Receive weights through a platform transport and load them, as
    UpdateWeightsFromDistributedReqInput does over a torch.distributed group."""

    # 用哪种传输方式。
    # a key of SRTPlatform.get_weight_update_handlers()
    handler: str
    # 传输需要的信息，例如名字、类型、形状。
    # what the transport needs to receive this bucket, e.g. names, dtypes, shapes, sources
    payload: Dict[str, Any] = {}
    # 更新后是否清空前缀缓存。旧缓存是用旧权重算的。
    # Whether to flush the cache after updating weights
    flush_cache: bool = True
    # 更新前是否先取消所有请求。
    # Whether to abort all requests before updating weights
    abort_all_requests: bool = False
    # 新权重的版本号，之后的结果里会带上它。
    # Optional: Update weight version along with weights
    weight_version: Optional[str] = None
    # 更新主模型、投机解码的草稿模型，还是都更新。
    # which runners the op applies to
    selector: Literal["target", "draft", "all"] = "all"
    # 是否把 PyTorch 暂存的空闲显存还给系统。
    # Whether to call torch.cuda.empty_cache() during flush
    torch_empty_cache: bool = False


# [略过] 上面命令的回复。
class PluginWeightUpdateReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str
    # 每张卡收到了多少个张量。
    # how many tensors each TP rank received, in rank order; load_weights skips names the
    # model does not know, so this is not a count of parameters written
    received_tensor_counts: List[int] = []

    # [略过] 把多份 DP 副本的回复合成一份。
    @classmethod
    def merged(cls, replies: List[PluginWeightUpdateReqOutput]):
        """One reply per attention-DP leader; all must succeed.

        Every leader gathered the same TP-wide counts, so the first reply's stand.
        """
        # 全部成功才算成功。
        success = all(reply.success for reply in replies)
        # 创建合并后的回复。
        return cls(
            success=success,
            message=" | ".join(reply.message for reply in replies),
            received_tensor_counts=replies[0].received_tensor_counts if success else [],
        )


# [略过] 检查权重是否正确，例如计算校验值。
class CheckWeightsReqInput(BaseReq, kw_only=True):
    # 做什么检查，默认计算校验值。
    action: str = "checksum"
    # 是否允许量化带来的误差。
    allow_quant_error: bool = False
    # 跳过哪些权重。
    # Substrings of tensor names to exclude from reset/compare/checksum.
    skip_tensor_list: Optional[List[str]] = None
    # 更新主模型、投机解码的草稿模型，还是都更新。
    # which runners the op applies to
    selector: Literal["target", "draft", "all"] = "all"
    # 只检查哪些权重。
    names: Optional[List[str]] = None


# [略过] 一张卡在各个并行维度上的位置。
# Wire versions of the pydantic ParallelismInfo/ChecksumInfo in
# sglang.srt.model_executor.weight_checker. Not array_like: the payload is read by field
# name and re-serialized to JSON, so it must stay a {field: value} map.
class ParallelismInfo(msgspec.Struct, kw_only=True):
    # 主模型还是草稿模型。
    # "target", or a draft role such as "draft" / "draft_step_0"
    role: str
    # TP（张量并行）编号。
    tp_rank: int
    # TP 一共几张卡。
    tp_size: int
    # DP（数据并行）编号。
    dp_rank: int
    # DP 一共几份。
    dp_size: int
    # PP（流水线并行）编号。
    pp_rank: int
    # PP 一共几段。
    pp_size: int
    # 全局编号。
    rank: int
    # 全局一共几张卡。
    size: int


# [略过] 一张卡上权重的校验值。
class ChecksumInfo(msgspec.Struct, kw_only=True):
    # 权重名 → 校验值。
    checksums: Dict[str, str]
    # 整张卡合起来的校验值。
    per_gpu_checksum: str
    # 这张卡的位置，每个模型一项。
    # one entry per role (target plus each draft runner); all share the GPU rank
    parallelism_info: List[ParallelismInfo]


# [略过] 检查权重的回复。
class CheckWeightsReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str
    # 每张卡的校验结果。
    # One ChecksumInfo per TP rank. The producer wraps the tp==1 result in a
    # one-element list so the shape is always a list.
    payload: Optional[List[ChecksumInfo]] = None


# 测试用：故意让每次前向变慢。
class SlowDownReqInput(BaseReq, kw_only=True):
    # 每次前向前睡多少秒，None 表示恢复正常。
    forward_sleep_time: Optional[float]


# 上面命令的回复。
class SlowDownReqOutput(BaseReq, kw_only=True):
    # 没有额外的字段。
    pass


# [略过] PD 分离：运行中切换角色，prefill 变 decode 或反过来。
class PdRoleSwitchReqInput(BaseReq, kw_only=True):
    # 目标角色。
    # Target role; "" is an invalid sentinel rejected by the handler.
    new_role: Literal["prefill", "decode", ""] = ""
    # 切换成 decode 后，录制哪些 batch size 的 CUDA graph。
    # Optional decode bs to capture on a flip to decode (capture-to-fit);
    # None uses the server's configured decode bs list.
    decode_cuda_graph_bs: Optional[List[int]] = None
    # CUDA graph 大约要占多少显存。
    # Measured graph footprint from a matching decode peer.
    decode_cuda_graph_memory_gb: Optional[float] = None
    # 只检查能不能切换，不真正切换。
    # Internal preflight across DP workers; does not change roles.
    prepare_only: bool = False


# [略过] 切换角色的回复。
class PdRoleSwitchReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool = False
    # 说明文字，失败时写原因。
    message: str = ""
    # 原来的角色。
    old_role: str = ""
    # 目标角色。
    new_role: str = ""
    # 切换失败后，能不能安全地退回原来的角色。
    safe_to_restore: bool = False


# 【一句话】取消请求。用户断开连接、超时，都会产生它。
# [坑] matches 用的是前缀匹配：rid="abc" 会同时取消 "abc" 和 "abc_1"。
#      这样取消一批请求只需发一条；但自定义 rid 时，不要让一个成为另一个的前缀。
class AbortReq(BaseReq, kw_only=True):
    # 是否取消所有请求。
    # Whether to abort all requests
    abort_all: bool = False
    # 结束原因。调度器主动取消时会填，再发回主进程。
    # The finished reason data (from BaseFinishReason.to_json())
    finished_reason: Optional[FinishReasonDict] = None
    # 取消的说明文字，可以返回给用户。
    abort_message: Optional[str] = None
    # [略过] 已生成的内容用的是哪个版本的权重。
    weight_versions: Optional[WeightVersionSpans] = None
    # [略过] PD 分离时，prefill 端用的权重版本。
    prefill_weight_versions: Optional[WeightVersionSpans] = None

    # 对象创建完后会自动执行。
    def __post_init__(self):
        # 没有给编号，
        # FIXME: This is a hack to keep the same with the old code
        if self.rid is None:
            # 就用空字符串，这样 matches 里的 startswith 不会报错。
            self.rid = ""

    # 【干什么】判断某个请求是不是要取消的对象。
    def matches(self, rid: str) -> bool:
        """Whether this abort targets the request `rid`."""
        # 取消全部，或者编号以 self.rid 开头。
        return self.abort_all or rid.startswith(self.rid)


# [略过] 告诉调度器：编码器处理图片失败了。
class EncoderDispatchErrorReq(BaseReq, kw_only=True):
    """Tokenizer-to-scheduler failure for one EPD encoder dispatch."""

    # 错误说明。
    error_msg: str
    # 错误码。
    error_code: int


# [略过] 哪些 DP 副本可用。
class ActiveRanksOutput(BaseReq, kw_only=True):
    # 第 i 项表示第 i 份副本是否可用。
    status: List[bool]


# [略过] 弹性扩容（运行中增加显卡）的结果通知。
class ElasticScaleUpdateReq(BaseReq, kw_only=True):
    """Report scale completion in physical EP and logical DP-slot units."""

    # 是否成功。
    success: bool
    # 扩容后实际有多少张卡。
    # Public Elastic EP state remains physical.
    effective_ep_size: int
    # 新增的副本从第几号开始。
    # DPC capacity and worker activation use logical DP slots.
    slot_offset: int = 0
    # 新增了几份副本。
    slot_count: int = 0
    # 失败原因。
    error: Optional[str] = None


# [略过] 发起弹性扩容。
class ScaleElasticEPReqInput(BaseReq, kw_only=True):
    """Request to scale EP by changing the effective EP size (dp_attention mode)."""

    # 目标是多少张卡。
    new_ep_size: int


# [略过] 发起扩容的回复。
class ScaleElasticEPReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str
    # 原来多少张卡。
    old_ep_size: int = 0
    # 目标多少张卡。
    new_ep_size: int = 0
    # 正在扩到多少张卡，没有在扩容时是 None。
    pending_ep_size: Optional[int] = None
    # 进行到哪一步。
    scale_phase: str = "idle"


# 查询调度器的内部状态。
class GetInternalStateReq(BaseReq, kw_only=True):
    # 没有额外的字段。
    pass


# 内部状态的回复。
class GetInternalStateReqOutput(BaseReq, kw_only=True):
    # 内部状态，字典格式。
    # A vars() dump of ServerArgs, left untyped because a struct would drift. The
    # producer sanitizes it with msgspec_to_builtins so every value is
    # msgpack-native.
    internal_state: Dict[str, Any]


# 运行中修改调度器的部分参数。
class SetInternalStateReq(BaseReq, kw_only=True):
    # 要改的参数名和新值，只支持数字。
    # Only numeric scheduler knobs are accepted (see Scheduler.set_internal_state).
    server_args: Dict[str, Union[int, float]]


# 修改参数的回复。
class SetInternalStateReqOutput(BaseReq, kw_only=True):
    # 是否改成功。
    updated: bool


# [略过] 查询 HiCache 第三级缓存的布局。
class GetHiCacheL3LayoutReq(BaseReq, kw_only=True):
    # 没有额外的字段。
    pass


# [略过] 缓存布局的回复。
class GetHiCacheL3LayoutReqOutput(BaseReq, kw_only=True):
    """Carry the L3 availability envelope, including explicit disabled replies."""

    # 布局信息，字典格式。
    # Untyped on purpose, like GetInternalStateReqOutput: the layout dict is
    # sanitized with msgspec_to_builtins and can evolve without a migration.
    layout: Dict[str, Any]


# 性能分析的两种动作。
class ProfileReqType(Enum):
    # 开始。
    START_PROFILE = 1
    # 停止。
    STOP_PROFILE = 2


# 开始或停止性能分析（记录每个算子花了多少时间）。
class ProfileReq(BaseReq, kw_only=True):
    # 开始还是停止。
    req_type: ProfileReqType = ProfileReqType.START_PROFILE
    # 结果写到哪个目录。
    # The output directory
    output_dir: Optional[str] = None
    # 从第几步开始记录。
    # Specify the steps to start the profiling
    start_step: Optional[int] = None
    # 记录多少步，到了就自动停止。
    # If set, it profile as many as this number of steps.
    # If it is set, profiling is automatically stopped after this step, and
    # the caller doesn't need to run stop_profile.
    num_steps: Optional[int] = None
    # 记录哪些内容，例如 CPU、GPU。
    # The activities to record. The choices are ["CPU", "GPU", "MEM", "RPD"]
    activities: Optional[List[str]] = None
    # 是否把 prefill 和 decode 分开记录。
    # Whether profile by stages (e.g., prefill and decode) separately
    profile_by_stage: bool = False
    # 是否记录算子来自哪一行代码。
    # Whether to record source information (file and line number) for the ops.
    with_stack: Optional[bool] = None
    # 是否记录算子输入的形状。
    # Whether to save information about operator’s input shapes.
    record_shapes: Optional[bool] = None
    # 这次分析的编号。
    profile_id: Optional[str] = None
    # 是否把所有卡的结果合成一个文件。
    # Merge profiles from all ranks into a single trace
    merge_profiles: bool = False
    # 文件名的前缀。
    # The prefix of the profile filenames
    profile_prefix: Optional[str] = None
    # 只记录哪些阶段。
    # Only profile these stages and ignore others
    profile_stages: Optional[List[str]] = None
    # 是否给每一步加上更详细的说明。
    # Add iteration-level annotations (KV / request aggregates) for roofline-style analysis
    detailed_annotations: bool = False


# 性能分析的回复。
class ProfileReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str


# 让垃圾回收不再检查现有对象，减少停顿。
class FreezeGCReq(BaseReq, kw_only=True):
    # 垃圾回收的触发频率。
    gc_threshold: Optional[List[int]] = None


# [略过] Rust 服务模式用的"收到了"回复。
class ControlAckOutput(BaseReq, kw_only=True):
    """The reply for a control request whose handler returns nothing
    (pause/continue generation, freeze_gc, configure_logging, close_session).
    Sent only to the Rust frontend, which waits for one reply per control
    request; the Python TokenizerManager fire-and-forgets these."""

    # 是否成功。
    success: bool = True


# 通知调度器退出。
# [坑] 和普通请求一样要广播给所有卡，这样大家在同一步退出。
#      如果一张卡先走，其他卡做通信时会永远等下去。
class ShutdownReq(BaseReq, kw_only=True):
    # 没有额外的字段。
    # Broadcast across TP ranks via the normal recv path, so all ranks break
    # the scheduler loop on the same iteration.
    pass


# 运行中修改日志设置。不想改的字段留 None。
class ConfigureLoggingReq(BaseReq, kw_only=True):
    # 是否记录请求。
    log_requests: Optional[bool] = None
    # 记录得多详细。
    log_requests_level: Optional[int] = None
    # 日志格式。
    log_requests_format: Optional[str] = None
    # 日志级别。
    log_level: Optional[str] = None
    # 保存请求的目录。
    dump_requests_folder: Optional[str] = None
    # 攒多少条写一次文件。
    dump_requests_threshold: Optional[int] = None
    # 崩溃时保存现场的目录。
    crash_dump_folder: Optional[str] = None
    # 不保存哪些字段。
    dump_requests_exclude_meta_keys: Optional[List[str]] = None


# 打开一个多轮对话的会话。
class OpenSessionReqInput(BaseReq, kw_only=True):
    # 会话最多存多长的文本。
    capacity_of_str_len: int
    # 会话编号。
    session_id: Optional[str] = None
    # 是否只允许在末尾追加。
    streaming: Optional[bool] = None
    # 多少秒没有新请求就自动关闭。
    timeout: Optional[float] = None


# 关闭会话。
class CloseSessionReqInput(BaseReq, kw_only=True):
    # 会话编号。
    session_id: str


# [略过] 释放长文档 OCR 保留的 KV 缓存。
class ReleaseUocrDocReqInput(BaseReq, kw_only=True):
    """Free the KV a split document retained for its next window."""

    # 文档编号。
    doc_id: str


# 打开会话的回复。
class OpenSessionReqOutput(BaseReq, kw_only=True):
    # 会话编号。
    session_id: Optional[str]
    # 是否成功。
    success: bool


# 健康检查的回复。没有内容，收到它就说明调度器还活着。
class HealthCheckOutput(BaseReq, kw_only=True):
    # 没有额外的字段。
    pass


# [略过] 记录 MoE 专家使用情况的三种动作。
class ExpertDistributionReqType(Enum):
    # 开始记录。
    START_RECORD = 1
    # 停止记录。
    STOP_RECORD = 2
    # 写到文件。
    DUMP_RECORD = 3


# [略过] 开始、停止或保存专家使用记录。
class ExpertDistributionReq(BaseReq, kw_only=True):
    # 做哪个动作。
    action: ExpertDistributionReqType


# [略过] 上面命令的回复。
class ExpertDistributionReqOutput(BaseReq, kw_only=True):
    # 没有额外的字段。
    pass


# 一个可以被模型调用的函数，格式和 OpenAI 的一样。
class Function(msgspec.Struct, kw_only=True, array_like=True):
    # 函数的用途，模型靠它判断该不该调用。
    description: Optional[str] = None
    # 函数名。
    name: Optional[str] = None
    # 参数的格式说明（JSON Schema）。
    parameters: Optional[Dict[str, Any]] = None

    # [略过] 让 FastAPI 能识别这个类型，并生成接口文档。
    @classmethod
    def __get_pydantic_core_schema__(cls, source, handler):
        # 交给公共函数处理。
        return msgspec_struct_pydantic_core_schema(cls, handler)


# 一个工具，目前就是在函数外面包一层。
class Tool(msgspec.Struct, kw_only=True, array_like=True):
    # 函数的内容。
    function: Function
    # 类型，目前只有函数。
    type: str = "function"

    # [略过] 同上。
    @classmethod
    def __get_pydantic_core_schema__(cls, source, handler):
        # 交给公共函数处理。
        return msgspec_struct_pydantic_core_schema(cls, handler)


# 从一段文本里提取函数调用。
class ParseFunctionCallReq(BaseReq, kw_only=True):
    # 要分析的文本。
    text: str  # The text to parse.
    # 有哪些可用的工具。
    tools: List[Tool] = msgspec.field(
        default_factory=list
    )  # A list of available function tools (name, parameters, etc.).
    # 用哪种解析器。不同模型输出的格式不同。
    tool_call_parser: Optional[str] = (
        None  # Specify the parser type, e.g. 'llama3', 'qwen', or 'mistral'. If not specified, tries all.
    )


# 把一段文本分成思考内容和正式回答。
class SeparateReasoningReqInput(BaseReq, kw_only=True):
    # 要分析的文本。
    text: str  # The text to parse.
    # 用哪种解析器。
    reasoning_parser: str  # Specify the parser type, e.g., "deepseek-r1".
    # 是否同时返回分段的思考内容。
    return_blocks: bool = False  # If True, also return segmented reasoning blocks.


# [略过] Google Vertex AI 平台的请求格式。
class VertexGenerateReqInput(BaseReq, kw_only=True):
    # 每一项是一条请求。
    # Both fields come from the JSON request body, so they are already
    # msgpack-native.
    instances: List[Dict[str, Any]]
    # 所有请求共用的参数。
    parameters: Optional[Dict[str, Any]] = None


# 让调度器执行一个指定的方法，见 Engine.collective_rpc。
class RpcReqInput(BaseReq, kw_only=True):
    # 方法名。
    method: str
    # 方法的参数。
    # collective_rpc kwargs are flat scalars across all in-tree callers.
    parameters: Optional[Dict[str, Union[bool, int, float, str, None]]] = None


# 执行方法的回复。
class RpcReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 说明文字，失败时写原因。
    message: str


# 从磁盘加载一个 LoRA。
class LoadLoRAAdapterReqInput(BaseReq, kw_only=True):
    # LoRA 的名字，请求里靠它来选择。
    # The name of the lora module to newly loaded.
    lora_name: str
    # LoRA 所在的目录。
    # The path of loading.
    lora_path: str
    # 是否固定在显存里，不被换出。
    # Whether to pin the LoRA adapter in memory.
    pinned: bool = False
    # 内部编号，由 TokenizerManager 生成。
    # The unique identifier for the LoRA adapter, which automatically generated in the `TokenizerManager`.
    lora_id: Optional[str] = None

    # 【干什么】变成 LoRARef：只保留名字、路径等基本信息，用来登记。
    def to_ref(self) -> LoRARef:
        # 逐个字段搬过去。
        return LoRARef(
            lora_id=self.lora_id,
            lora_name=self.lora_name,
            lora_path=self.lora_path,
            pinned=self.pinned,
        )


# 卸载一个 LoRA。
class UnloadLoRAAdapterReqInput(BaseReq, kw_only=True):
    # LoRA 的名字，请求里靠它来选择。
    # The name of lora module to unload.
    lora_name: str
    # 内部编号，由 TokenizerManager 生成。
    # The unique identifier for the LoRA adapter, which automatically generated in the `TokenizerManager`.
    lora_id: Optional[str] = None

    # 【干什么】变成 LoRARef，用来登记。
    def to_ref(self) -> LoRARef:
        # 卸载不需要路径。
        return LoRARef(
            lora_id=self.lora_id,
            lora_name=self.lora_name,
        )


# 直接用张量加载一个 LoRA。
class LoadLoRAAdapterFromTensorsReqInput(BaseReq, kw_only=True):
    # LoRA 的名字，请求里靠它来选择。
    lora_name: str
    # LoRA 的配置。
    # The PEFT adapter_config.json, already JSON — a tighter type would only add
    # decode strictness with no benefit.
    config_dict: Dict[str, Any]
    # 转成字节的 LoRA 权重，每张卡一份。
    # One serialized copy of the adapter tensors per TP rank; each rank
    # deserializes only its own copy. Same normalization conventions as
    # UpdateWeightsFromTensorReqInput.serialized_named_tensors.
    serialized_named_tensors: Annotated[List[bytes], Base64Bytes()]
    # 是否固定在显存里，不被换出。
    pinned: bool = False
    # [略过] LoRA 额外增加的 token。
    added_tokens_config: Optional[Dict[str, int]] = None
    # 内部编号，由 TokenizerManager 生成。
    lora_id: Optional[str] = None
    # 权重的格式。
    load_format: Optional[str] = None
    # [略过] 用来检查传输是否出错。
    expected_checksums: Optional[Dict[str, str]] = None

    # 【干什么】变成 LoRARef，用来登记。
    def to_ref(self) -> LoRARef:
        # 没有真正的路径，写一个特殊标记。
        return LoRARef(
            lora_id=self.lora_id,
            lora_name=self.lora_name,
            lora_path="__tensor__",
            pinned=self.pinned,
        )


# 加载或卸载 LoRA 的回复，三种命令共用。
class LoRAUpdateOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 失败原因。
    error_message: Optional[str] = None
    # 现在已经加载的所有 LoRA。
    loaded_adapters: Optional[Dict[str, Union[str, LoRARef]]] = None


LoadLoRAAdapterReqOutput = UnloadLoRAAdapterReqOutput = (
    LoadLoRAAdapterFromTensorsReqOutput
) = LoRAUpdateOutput


# [略过] 暂时不处理新请求，或恢复处理。
class BlockReqType(Enum):
    # 暂停处理。
    BLOCK = 1
    # 恢复处理。
    UNBLOCK = 2


# [略过] 训练和推理共用显卡时用：等一批请求到齐再开始。
class BlockReqInput(BaseReq, kw_only=True):
    # 暂停还是恢复。
    req_type: BlockReqType


# [略过] 控制张量导出工具（调试用）。
class DumperControlReqInput(BaseReq, kw_only=True):
    # 做什么操作。
    method: str
    # 操作的参数。
    # JSON request body (guarded to be a dict at the /dumper endpoint).
    body: Dict[str, Any]


# [略过] 上面命令的回复。
class DumperControlReqOutput(BaseReq, kw_only=True):
    # 是否成功。
    success: bool
    # 每个进程的回复。
    # JSON-native per-worker response dicts.
    response: List[Dict[str, Any]]
    # 错误说明。
    error: str = ""


# The following request types are either defined in other files,
# or not subclasses of BaseReq/BaseBatchReq, so we skip the check for them.
_IGNORE_REQ_TYPES_CHECK = (
    GenerateReqInput.__name__,
    EmbeddingReqInput.__name__,
)


# 【干什么】检查本文件里的类有没有按规矩命名：名字以 Req/Input/Output 结尾的，
# 必须继承 BaseReq 或 BaseBatchReq，反过来也一样。
# 【何时被调用】本文件被导入时。写错了，程序一启动就会报错。
def _check_all_req_types():
    """A helper function to check all request types are defined in this file."""
    import inspect
    import sys

    # 找出本文件里的所有类。
    all_classes = inspect.getmembers(sys.modules[__name__], inspect.isclass)
    # 逐个检查。
    for class_type in all_classes:
        # 类名。
        # check its name
        name = class_type[0]
        # 是从别的文件导入的。
        if class_type[1].__module__ != __name__:
            # 跳过。
            continue
        # 在例外名单里。
        if name in _IGNORE_REQ_TYPES_CHECK:
            # 跳过。
            continue
        # 名字看起来是消息。
        is_io_struct = (
            name.endswith("Req") or name.endswith("Input") or name.endswith("Output")
        )
        # 确实继承了基类。
        is_base_req = issubclass(class_type[1], BaseReq) or issubclass(
            class_type[1], BaseBatchReq
        )
        # 名字像，却没有继承。
        if is_io_struct and not is_base_req:
            # 报错。
            raise ValueError(f"{name} is not a subclass of BaseReq or BaseBatchReq.")
        # 继承了，名字却不像。
        if is_base_req and not is_io_struct:
            # 报错。
            raise ValueError(
                f"{name} is a subclass of BaseReq but not follow the naming convention."
            )


_check_all_req_types()


# 【干什么】把一个对象转成 PickleWrapper。默认用 pickle 传输，直接返回原对象。
def wrap_as_pickle(obj: object) -> object:
    # 没有内容。
    if obj is None:
        # 返回 None。
        return None
    # 默认走这里：整条消息会一起用 pickle 转换。
    if _USE_PICKLE_IPC:
        # 原样返回。
        return obj
    # 用 msgpack 传输时，先转成字节再包起来。
    return PickleWrapper(pickle.dumps(obj))


# 【干什么】还原，和上一个函数相反。
def unwrap_from_pickle(obj: Optional[object]) -> Optional[object]:
    # 没有内容。
    if obj is None:
        # 返回 None。
        return None
    # 默认走这里：已经是原对象。
    if _USE_PICKLE_IPC:
        # 原样返回。
        return obj
    # 没有包装过。
    if not isinstance(obj, PickleWrapper):
        # 原样返回。
        # Already materialized: the embedded Rust server attaches in-process
        # objects (native-MM `mm_inputs`) without a pickle hop.
        return obj
    # 从字节还原成对象。
    return pickle.loads(obj.data)


# [略过] 【干什么】只转换对象里 msgpack 传不了的那些字段。
def wrap_object_fields_as_pickle(
    # 图片等输入，或者替换用的向量。
    obj: Optional[Union[MultimodalProcessorOutput, PositionalEmbeds]],
):
    """Pickle the object-typed values in obj that msgpack would not round-trip."""
    # 没有内容，或者用 pickle 传输。
    if obj is None or _USE_PICKLE_IPC:
        # 原样返回。
        return obj
    # 逐个字段检查并转换。
    return obj.map_object_fields(pickle_unfaithful_values)


# [略过] 【干什么】还原，和上一个函数相反。
def unwrap_object_fields_from_pickle(
    # 图片等输入，或者替换用的向量。
    obj: Optional[Union[MultimodalProcessorOutput, PositionalEmbeds]],
):
    """Inverse of wrap_object_fields_as_pickle."""
    # 没有内容，或者用 pickle 传输。
    if obj is None or _USE_PICKLE_IPC:
        # 原样返回。
        return obj
    # 逐个字段还原。
    return obj.map_object_fields(unpickle_values)


_struct_types = tuple(
    cls
    for cls in BaseReq.__subclasses__()
    + BaseBatchReq.__subclasses__()
    + [PickleWrapper]
)
# Primitive types that msgpack can serialize directly without PickleWrapper.
# Do not include str here: msgspec rejects a Union containing both str and bytes
# as multiple str-like arms. Top-level strings use PickleWrapper; string fields
# inside typed structs are still decoded by their struct schemas.
_primitive_types = (int, float, bool, bytes)
_all_types = _struct_types + _primitive_types

_msgpack_encoder = msgspec.msgpack.Encoder(enc_hook=enc_hook)
_msgpack_decoder = msgspec.msgpack.Decoder(
    Union[_all_types], dec_hook=dec_hook, ext_hook=ext_hook
)
_USE_PICKLE_IPC = envs.SGLANG_USE_PICKLE_IPC.get()


# [略过] 【干什么】插件可以用它登记新的消息类型。
def hook_custom_types(*new_types: Type):
    # 要修改模块级的变量。
    global _msgpack_decoder, _all_types
    # 加到类型列表里。dict.fromkeys 可以去重，同时保持顺序。
    _all_types = tuple(dict.fromkeys(_all_types + new_types))
    # 用新的类型列表重新创建解码器。
    _msgpack_decoder = msgspec.msgpack.Decoder(
        Union[_all_types], dec_hook=dec_hook, ext_hook=ext_hook
    )


# 【干什么】msgpack 发送前检查类型。名字里有 wrap，但现在只检查，不会自动包装。
def _maybe_wrap_pickle(obj: Any) -> Any:
    # 是消息类或基本类型。
    if isinstance(obj, (msgspec.Struct, *_primitive_types)):
        # 可以直接传。
        return obj

    # 其他类型报错，提醒开发者写清楚类型。
    raise TypeError(
        f"Cannot serialize object of type {type(obj)} over msgpack IPC. "
        "Add a precise msgspec-compatible type, or use an explicit PickleWrapper "
        "field via wrap_as_pickle(...) for the opaque payload."
    )


# 【干什么】收到后，如果是包装过的就还原。
def _maybe_unwrap_pickle(obj: Any) -> Any:
    # 包装过。
    if isinstance(obj, PickleWrapper):
        # 从字节还原。
        obj = pickle.loads(obj.data)
        # 开了调试日志。
        if envs.SGLANG_LOG_PICKLE_IPC_OBJECTS.get():
            logger.info(f"Object of type {type(obj)} is unwrapped from PickleWrapper.")
        # 返回还原后的对象。
        return obj

    # 没包装过，原样返回。
    return obj


# 【干什么】对象 → msgpack 字节。
def msgpack_encode(obj: Any) -> bytes:
    # 先检查类型，再编码。
    return _msgpack_encoder.encode(_maybe_wrap_pickle(obj))


# 【干什么】msgpack 字节 → 对象。
def msgpack_decode(data: bytes) -> Any:
    # 先解码，再还原。
    return _maybe_unwrap_pickle(_msgpack_decoder.decode(data))


# 【干什么】发送一条消息。调度器和反分词进程用它（同步版）。
# flags 一般是 0，表示普通发送。
def sock_send(socket: zmq.Socket, obj: Any, flags: int = 0) -> None:
    # 默认为 True，走这里。
    if _USE_PICKLE_IPC:
        # 用 pickle 序列化后发送。
        socket.send_pyobj(obj, flags=flags, protocol=pickle.HIGHEST_PROTOCOL)
        # 发完就返回。
        return

    # 关闭 pickle 时，改用 msgpack 序列化后发送。
    socket.send(msgpack_encode(obj), flags=flags)


# 【干什么】接收一条消息。flags=zmq.NOBLOCK 时不等待，没有消息就抛出 ZMQError。
def sock_recv(socket: zmq.Socket, flags: int = 0) -> Any:
    # 默认为 True，走这里。
    if _USE_PICKLE_IPC:
        # 接收并用 pickle 还原。
        return socket.recv_pyobj(flags=flags)

    # 关闭 pickle 时，先收到原始字节。
    data = socket.recv(flags=flags)
    # 再用 msgpack 还原成对象。
    return msgpack_decode(data)


# 【干什么】sock_send 的异步版本，TokenizerManager 用它。发不出去时会让出执行权。
async def async_sock_send(socket: zmq.asyncio.Socket, obj: Any, flags: int = 0) -> None:
    # 默认为 True，走这里。
    if _USE_PICKLE_IPC:
        # 用 pickle 转换后发送。
        await socket.send_pyobj(obj, flags=flags, protocol=pickle.HIGHEST_PROTOCOL)
        # 发完就返回。
        return

    # 关闭 pickle 时，用 msgpack 转换后发送。
    await socket.send(msgpack_encode(obj), flags=flags)


# 【干什么】接收一条消息的异步版，主进程用它。等待期间可以处理其他请求。
async def async_sock_recv(socket: zmq.asyncio.Socket, flags: int = 0) -> Any:
    # 默认为 True，走这里。
    if _USE_PICKLE_IPC:
        # await：没有消息时让出执行权。
        return await socket.recv_pyobj(flags=flags)

    # 先收到原始字节。
    data = await socket.recv(flags=flags)
    # 再还原成对象。
    return msgpack_decode(data)
