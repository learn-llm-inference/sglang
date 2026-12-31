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
# 【这个文件管什么】独立的反分词进程：把新 token id 变成新文本。
# 【在全局的位置】Scheduler → 这里 → TokenizerManager
#   收到 BatchTokenIDOutput，发出 BatchStrOutput
# 【对照 nano-vllm】对应 generate() 最后的 tokenizer.decode(token_ids)。
#   最大的不同：nano-vllm 等全部生成完才解码一次；这里要边生成边解码，还不能出乱码。
# 【建议阅读顺序】event_loop → handle_batch_token_id_out → _decode_batch_token_id_output
#   → incremental_detokenize.py 的 DetokenizeState.step
# 【第一遍可跳过】beam search、base64 编码、多分词进程（multi_http_worker）
# ============================================================
"""DetokenizerManager is a process that detokenizes the token ids."""

import logging
import signal
import traceback
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union

import psutil
import pybase64
import setproctitle
import torch
import zmq

from sglang.srt.beam_search.output import (
    decode_beam_search_output,
    is_beam_search_batch,
)
from sglang.srt.environ import envs
from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.kv_canary.perturb.detokenizer import (
    maybe_perturb_batch_token_id_out,
)
from sglang.srt.managers.incremental_detokenize import (
    DETOKENIZER_MAX_STATES,
    DetokenizeHeader,
    DetokenizeState,
    DetokenizeStateTable,
)
from sglang.srt.managers.io_struct import (
    BatchEmbeddingOutput,
    BatchStrOutput,
    BatchTokenIDOutput,
    ConfigureLoggingReq,
    DetokenizeReleaseReq,
    FreezeGCReq,
    row_output_ids,
    sock_recv,
    sock_send,
)
from sglang.srt.managers.multi_tokenizer_mixin import MultiHttpWorkerDetokenizerMixin
from sglang.srt.observability.cpu_monitor import start_cpu_monitor_thread
from sglang.srt.parser.response_template import tool_close_token_ids
from sglang.srt.plugins import load_plugins
from sglang.srt.runtime_context import (
    get_device,
    get_model,
    get_observability,
    get_serving,
    publish,
)
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils import (
    configure_gc_logging,
    configure_logger,
    freeze_gc,
    kill_itself_when_parent_died,
)
from sglang.srt.utils.byte_level import ByteLevelRecovery
from sglang.srt.utils.common import TypeBasedDispatcher
from sglang.srt.utils.network import get_zmq_socket
from sglang.srt.utils.patch_tokenizer import decode_without_hf_kwargs
from sglang.srt.utils.watchdog import Watchdog

logger = logging.getLogger(__name__)


# 【一句话】见文件头。
# 【谁创建，活多久】run_detokenizer_process 创建，默认整个引擎一份。
# 【关键字段】detokenize_state_table：rid → 该请求的解码进度
class DetokenizerManager(MultiHttpWorkerDetokenizerMixin):
    """DetokenizerManager is a process that detokenizes the token ids."""

    # 按字节补全半个字符的工具。有的分词器不支持，就是 None。
    byte_recovery: ByteLevelRecovery | None = None

    # 【干什么】依次做好四项准备，之后就可以进入 event_loop。
    def __init__(
        self,
        # 启动参数。
        server_args: ServerArgs,
        # 通信地址。
        port_args: PortArgs,
    ):
        # 第一步：建立与其他进程的连接。
        # Init inter-process communication
        self.init_ipc_channels(port_args, server_args)

        # 第二步：加载分词器。
        # Init tokenizer
        self.init_tokenizer(server_args)

        # 第三步：准备解码进度表、看门狗等。
        # Init running status
        self.init_running_status(server_args)

        # 第四步：登记各类消息由谁处理。
        # Init dispatcher
        self.init_request_dispatcher()

    # 【干什么】建立一收一发两条连接。
    def init_ipc_channels(self, port_args: PortArgs, server_args: ServerArgs):
        # 创建 ZMQ 上下文，参数 2 是后台 IO 线程数。
        context = zmq.Context(2)
        # 从调度器收。最后一个参数 True 表示由这一端绑定地址，对方来连接。
        self.recv_from_scheduler = get_zmq_socket(
            # PULL = 只收不发。
            context, zmq.PULL, port_args.detokenizer_ipc_name, True
        )
        # 默认只有一个分词进程。
        # In multi-tokenizer mode, results are pushed back to each tokenizer worker
        # directly via SocketMapping inside multi_http_worker_event_loop, so the
        # single send_to_tokenizer socket is unused.
        if get_serving().tokenizer_worker_num == 1:
            # 把文本发回主进程。
            self.send_to_tokenizer = get_zmq_socket(
                # PUSH = 只发不收；False 表示连接到主进程已绑定的地址。
                context, zmq.PUSH, port_args.tokenizer_ipc_name, False
            )

    # 【干什么】加载分词器，解码要用。
    def init_tokenizer(self, server_args: ServerArgs):
        # 用户声明了不需要分词器。
        if get_serving().skip_tokenizer_init:
            # 不加载。
            self.tokenizer = None
            # 词表大小也就不知道。
            self.vocab_size = None
        else:
            # 默认情况：加载分词器，与主进程用的是同一个。
            self.tokenizer = get_tokenizer(
                # 分词器路径，默认与模型路径相同。
                get_serving().tokenizer_path,
                # 用快速版还是普通版。
                tokenizer_mode=get_serving().tokenizer_mode,
                # 是否允许运行模型目录里自带的代码。
                trust_remote_code=get_model().trust_remote_code,
                # 模型的版本号。
                revision=get_model().revision,
                # 用哪个库实现。
                tokenizer_backend=get_serving().tokenizer_backend,
            )
            # 尝试创建按字节补全的工具，分词器不支持时得到 None。
            self.byte_recovery = ByteLevelRecovery.create(self.tokenizer)
            try:
                # 词表大小，包含后来添加的特殊 token。
                self.vocab_size = len(self.tokenizer)
            # 有的分词器不支持 len()，
            except TypeError:
                # 就读它的 vocab_size 属性。
                self.vocab_size = getattr(self.tokenizer, "vocab_size", None)

    # 【干什么】准备运行时要用的各种状态。
    def init_running_status(self, server_args: ServerArgs):
        # 解码进度表：编号 → 进度。
        self.detokenize_state_table = DetokenizeStateTable(
            # 最多存多少个请求，默认 65536（1 << 16）。
            capacity=DETOKENIZER_MAX_STATES
        )
        # 是否关闭批量解码。
        self.disable_tokenizer_batch_decode = (
            # 由用户设置。
            get_serving().disable_tokenizer_batch_decode
        )
        # [略过] 是否使用 gpt-oss 的工具调用格式，它的结束 token 要特殊处理。
        self.is_tool_call_parser_gpt_oss = get_serving().tool_call_parser == "gpt-oss"
        # [略过] 表示"工具调用结束"的 token，不能被当作停止词删掉。
        self.tool_close_token_ids = tool_close_token_ids(
            # 由解析器类型和分词器决定。
            get_serving().tool_call_parser, self.tokenizer
        )

        # 看门狗：长时间没有动静就打印调用栈，帮助排查卡死。
        self.soft_watchdog = Watchdog.create(
            # 日志里显示的名字。
            debug_name="DetokenizerManager",
            # 超过多久算卡住。
            watchdog_timeout=get_device().soft_watchdog_timeout,
            # soft 表示只打日志，不杀进程。
            soft=True,
            # [略过] 测试用：故意卡住一段时间。
            test_stuck_time=envs.SGLANG_TEST_STUCK_DETOKENIZER.get(),
        )
        # 垃圾回收耗时较长时，打印日志。
        configure_gc_logging("Detokenizer Manager")

        # 开启了指标，
        if get_observability().enable_metrics:
            # 就启动一个线程，统计本进程用了多少 CPU。
            start_cpu_monitor_thread("detokenizer")

    # 【干什么】登记"什么类型的消息交给哪个函数"。生成结果走 handle_batch_token_id_out。
    def init_request_dispatcher(self):
        # 按消息类型分派的工具。
        self._request_dispatcher = TypeBasedDispatcher(
            # 每一项是：（消息类型，处理函数）。
            [
                # 向量结果：不用解码，原样转发。
                (BatchEmbeddingOutput, self.handle_batch_embedding_out),
                # 生成结果：最主要的一种。
                (BatchTokenIDOutput, self.handle_batch_token_id_out),
                # 请求在别处结束了，通知这里释放它的进度。
                (DetokenizeReleaseReq, self.handle_detokenize_release_req),
                # 整理内存，减少垃圾回收造成的停顿。
                (FreezeGCReq, self.handle_freeze_gc_req),
                # 修改日志级别。
                (ConfigureLoggingReq, self.handle_configure_logging_req),
            ]
        )

    # 【干什么】进程的主循环：收一条 → 处理 → 发一条。
    # 【何时被调用】进程启动后一直运行。
    # 【副作用】更新各请求的解码进度；向 TokenizerManager 发文本。
    #
    # [图]
    #   sock_recv --> _request_dispatcher --> handler --> sock_send
    #       ^             (by type)                           |
    #       +-------------------------------------------------+
    #
    # 为什么单独一个进程：解码是纯 CPU 工作，和调度循环抢同一个 GIL 会拖慢 GPU。
    def event_loop(self):
        """The event loop that handles requests"""
        # 永远循环，进程退出时才停。
        while True:
            # 这里是阻塞等待：没有消息就睡着，不占 CPU。与调度器不同，它没有别的事要做。
            # 等待时停掉看门狗，因为"没消息"不等于"卡住"。
            with self.soft_watchdog.disable():
                # 收一条消息，并还原成对象。
                recv_obj = sock_recv(self.recv_from_scheduler)
            # 按类型找到处理函数并执行。
            output = self._request_dispatcher(recv_obj)
            # 有些消息处理完不需要回复（例如"释放某个请求的状态"），那就不发。
            if output is not None:
                # 发给主进程。
                sock_send(self.send_to_tokenizer, output)
            # 告诉看门狗"我还活着"，重新计时。
            self.soft_watchdog.feed()

    # 【干什么】请求结束时，把触发结束的停止词从输出里去掉。
    # [例] 停止词 "END"，输出 "hello END" → 返回 "hello "
    #      no_stop_trim=True 时保留停止词。
    def trim_matched_stop(
        # output 可以是文本，也可以是 token 列表，两种都会用到。
        self, output: Union[str, List[int]], finished_reason: Dict, no_stop_trim: bool
    ):
        # 还没结束，
        if not finished_reason:
            # 不需要处理。
            return output

        # 是什么触发了结束：停止词（字符串）或停止 token（整数）。
        matched = finished_reason.get("matched", None)
        # 没有，说明是因为长度到了等原因结束，
        if matched is None:
            # 没有东西要去掉。
            return output

        # TODO(lmzheng): handle the case where multiple stop strs are hit

        # 停止词，并且处理的是文本。
        # Trim stop str.
        if isinstance(matched, str) and isinstance(output, str):
            # 找到它第一次出现的位置。
            pos = output.find(matched)
            # 没找到，
            if pos == -1:
                # 原样返回。
                return output
            # 停止词结尾的位置。
            end = pos + len(matched)
            # 要保留就截到结尾处，不保留就截到开头处。停止词后面的内容都不要。
            return output[:end] if no_stop_trim else output[:pos]

        # 停止 token，并且处理的是 token 列表。
        # Trim stop token.
        if isinstance(matched, int) and isinstance(output, list):
            # 用户要求保留，
            if no_stop_trim:
                # 原样返回。
                return output
            # [略过] gpt-oss 的工具调用结束标记，后面的解析器还要用，不能删。
            # 200012 <|call|> is the tool call token and one of eos tokens for gpt-oss model
            if output[-1] == 200012 and self.is_tool_call_parser_gpt_oss:
                # 保留。
                return output
            # [略过] 其他模型的工具调用结束标记，
            if output[-1] in self.tool_close_token_ids:
                # 同样保留。
                return output
            # 触发了停止 token，至少会有这一个。
            assert len(output) > 0
            # 去掉最后一个 token。
            # NOTE: We can always assume the last token is the matched stop token
            return output[:-1]
        # 类型对不上（例如停止词配 token 列表），这里不处理。
        # 文本形式会在之后再检查一次。
        return output

    # 【干什么】向量结果不是文字，不用解码。
    def handle_batch_embedding_out(self, recv_obj: BatchEmbeddingOutput):
        # 原样返回，由 event_loop 转发。
        # If it is embedding model, no detokenization is needed.
        return recv_obj

    # 【干什么】批量解码，返回每行的文本。
    # 怎么读：一次解码很多行比逐行快；但同一次调用只能用一套参数，
    #        所以参数不同的行要先分组。空行直接得到 ""，不送去解码。
    def _grouped_batch_decode(
        self,
        # 每行要解码的 token。
        ids_list: List[List[int]],
        # 每行是否跳过特殊 token。
        skip_list: List[bool],
        # 每行是否在特殊 token 之间加空格。
        space_list: List[bool],
    ) -> List[str]:
        """Batch decode with grouping by (skip_special_tokens, spaces_between_special_tokens)."""
        # 总行数。
        n = len(ids_list)
        # 没有数据，
        if n == 0:
            # 直接返回。
            return []

        # 记录哪些行不是空的。None 表示没有空行。
        # Empty token spans decode to "" but tokenizer.batch_decode (and the
        # slow per-row decode_without_hf_kwargs path) still pays per-row
        # overhead; under high-concurrency streaming this adds up. Filter
        # empties out, decode the rest, then scatter back.
        keep_idx: Optional[List[int]] = None
        # 至少有一行是空的。
        if not all(ids_list):
            # 找出非空行的行号。
            # [例] ids_list = [[1], [], [2]] → keep_idx = [0, 2]
            keep_idx = [i for i, ids in enumerate(ids_list) if ids]
            # 全是空的，
            if not keep_idx:
                # 直接返回同样数量的空字符串。
                return [""] * n
            # 只留下非空行。
            ids_list = [ids_list[i] for i in keep_idx]
            # 参数也要跟着筛选，行号才对得上。
            skip_list = [skip_list[i] for i in keep_idx]
            # 同上。
            space_list = [space_list[i] for i in keep_idx]

        # 不是 HuggingFace 的快速分词器，不支持批量解码。
        if not getattr(self.tokenizer, "is_fast", False):
            # 只能逐行解码。
            decoded = [
                # 用分词器自己的方法。
                decode_without_hf_kwargs(self.tokenizer, ids, skip)
                # 每行一次。
                for ids, skip in zip(ids_list, skip_list)
            ]
        else:
            # 快速分词器：先看第一行的参数。
            # fast path: all rows share the same (skip, space) flags.
            first_skip, first_space = skip_list[0], space_list[0]
            # 检查所有行的参数是否都和第一行相同。
            if all(
                # 两个参数都要相同，
                s == first_skip and sp == first_space
                # 逐行比较。
                for s, sp in zip(skip_list, space_list)
            ):
                # 都相同，一次全部解码。这是最常见的情况。
                decoded = self.tokenizer.batch_decode(
                    # 所有行。
                    ids_list,
                    # 是否跳过特殊 token，例如 <eos>。
                    skip_special_tokens=first_skip,
                    # 是否在特殊 token 之间加空格。
                    spaces_between_special_tokens=first_space,
                )
            else:
                # 参数不同，就按参数分组：参数组合 → 行号列表。
                # Group indices by (skip, space) tuple and decode each group.
                groups: Dict[Tuple[bool, bool], List[int]] = defaultdict(list)
                # 逐行查看，
                for idx, (skip, space) in enumerate(zip(skip_list, space_list)):
                    # 放进对应的组。
                    groups[(skip, space)].append(idx)

                # 先准备好位置，之后按行号填。
                decoded = [""] * len(ids_list)
                # 逐组处理。
                for (skip, space), indices in groups.items():
                    # 组内参数相同，可以批量解码。
                    group_decoded = self.tokenizer.batch_decode(
                        # 取出这一组的行。
                        [ids_list[idx] for idx in indices],
                        # 这一组共用的参数。
                        skip_special_tokens=skip,
                        # 同上。
                        spaces_between_special_tokens=space,
                    )
                    # 解码结果与行号一一对应，
                    for idx, text in zip(indices, group_decoded):
                        # 填回原来的位置。
                        decoded[idx] = text

        # 没有空行，
        if keep_idx is None:
            # 直接返回。
            return decoded
        # 有空行：先全部填空字符串，
        results = [""] * n
        # 再把解码结果，
        for i, text in zip(keep_idx, decoded):
            # 放回原来的行。
            results[i] = text
        # 返回，行数与输入相同。
        return results

    # 【干什么】把这批新 token 追加到各请求的解码进度里，返回每行对应的状态。
    # [状态] 某请求已有 decode_ids=[尾巴, 11]，新来 [12] → [尾巴, 11, 12]
    # [坑] header（解码参数和 prompt 结尾）只在该请求的第一条输出里带来，之后靠本地记住。
    #      状态数量有上限，超出会挤掉最早的，那个请求后面的文本就丢了（见下面的警告）。
    def _update_detokenize_states(
        # 一批新 token。
        self, recv_obj: BatchTokenIDOutput
    ) -> List[Optional[DetokenizeState]]:
        # 词表大小，用来过滤不合法的 token id。
        vocab_size = self.vocab_size
        # 随第一条输出带来的解码参数，可能整批都没有。
        headers = recv_obj.detokenize_headers
        # [略过] beam search 的结果。
        beam_outputs = recv_obj.beam_search_output
        # 按行存放每个请求的状态。
        states = []
        # 逐行处理。
        for i, rid in enumerate(recv_obj.rids):
            # 这一行有没有带解码参数。
            header = None if headers is None else headers[i]
            # 带了，说明这是该请求的第一条输出。
            if header is not None:
                # 新建一份进度。
                s = self.detokenize_state_table.start(
                    # 编号、解码参数、词表大小。
                    rid=rid, header=header, vocab_size=vocab_size
                )
                # 支持按字节补全时，
                if self.byte_recovery is not None:
                    # 不把 prompt 的结尾当作上下文，避免 prompt 末尾的半个字符吞掉输出。
                    # A partial prompt byte must not swallow the first output byte.
                    s.surr_offset = s.read_offset
            # 不是第一条，就从表里找。找不到说明被挤掉或已经释放，只能打警告。
            elif (s := self.detokenize_state_table.get(rid)) is None:
                logger.warning(
                    f"Dropped the text of an output for {rid=}, which has no detokenize "
                    "state: it was evicted, or already released when the request "
                    "ended outside the output stream. The detokenizer keeps at most "
                    f"SGLANG_DETOKENIZER_MAX_STATES={DETOKENIZER_MAX_STATES} states. "
                    "For more details, see: https://github.com/sgl-project/sglang/issues/2812"
                )
            # 找到了状态，
            if s is not None:
                # 追加这次的新 token。
                s.append_row(
                    # 编号，报错时显示。
                    rid=rid,
                    # 这一行新增的 token。
                    output_ids=row_output_ids(recv_obj, i),
                    # 总共应该有多少个，用来检查有没有漏收。
                    completion_tokens=recv_obj.completion_tokens[i],
                    # [略过] 是不是 beam search。
                    is_beam=beam_outputs is not None and beam_outputs[i] is not None,
                    # 词表大小。
                    vocab_size=vocab_size,
                )
            # 找不到状态的行，放进去的是 None。
            states.append(s)
        # 与输入的行一一对应。
        return states

    # 【干什么】增量解码：算出每个请求这次新增了哪些文本。
    # 【何时被调用】handle_batch_token_id_out，每收到一批 token。
    # 【输入 / 输出】states 每行一个请求的解码进度；返回每行新增的文本，可能是 ""。
    # 【副作用】推进各请求的解码位置；请求结束时释放它的状态。
    #
    # 不能只解码新 token，有两个原因：
    #   1. 有些分词器单独解码一个词时会丢掉前面的空格
    #   2. 一个汉字可能由几个 token 拼成，只解码一半会得到乱码 "\ufffd"
    # 办法：带上前面几个 token 一起解码，解两次，再相减。
    #
    # [图]
    #   decode_ids:  [ ... c1 c2 c3 | n1 n2 ]
    #                      |-- surr --|      旧内容，当上下文（prompt 结尾或已输出的）
    #                      |------ read ------|  上下文 + 新 token
    #   new text = decode(read) - decode(surr)
    #
    # [例] surr 解码得 "Hello"，read 解码得 "Hello world" → 新增 " world"
    def _decode_batch_token_id_output(
        self, recv_obj: BatchTokenIDOutput, states: List[Optional[DetokenizeState]]
    ):
        # 总行数。
        bs = len(recv_obj.rids)

        # 第 1 段：为每行准备好 read 和 surr 两串 token。
        read_ids, surr_ids, skip_list, space_list = [], [], [], []
        # 逐行准备。
        for i, s in enumerate(states):
            # 没有状态，没法解码。
            if s is None:
                # 用空列表占位，保证行号对得上。
                # Empty ids decode to "", whatever the flags.
                read_ids.append([])
                # 同上。
                surr_ids.append([])
                # 参数随便填，不会用到。
                skip_list.append(True)
                # 同上。
                space_list.append(True)
                # 处理下一行。
                continue
            # 由状态算出要解码的两串 token。
            row_read_ids, row_surr_ids = s.decode_inputs(
                # 结束原因；结束时要去掉停止 token。
                finished_reason=recv_obj.finished_reasons[i],
                # 去掉停止 token 的函数。
                trim_matched_stop=self.trim_matched_stop,
            )
            # 上下文 + 新 token。
            read_ids.append(row_read_ids)
            # 只有上下文。
            surr_ids.append(row_surr_ids)
            # 是否跳过特殊 token。
            skip_list.append(s.header.skip_special_tokens)
            # 是否在特殊 token 之间加空格。
            space_list.append(s.header.spaces_between_special_tokens)

        # 第 2 段：批量解码两次。解码最费时，凑成一批做比逐个请求快。
        # 默认使用批量解码。
        # Decode token ids to strings
        if not self.disable_tokenizer_batch_decode:
            # 第一次：只解码上下文。
            surr_texts = self._grouped_batch_decode(surr_ids, skip_list, space_list)
            # 第二次：解码上下文 + 新 token。
            read_texts = self._grouped_batch_decode(read_ids, skip_list, space_list)
        else:
            # 用户关闭了批量解码：改成逐行解码，慢一些。
            # Do not use batch decode to prevent some detokenization edge cases (e.g., gpt-oss).
            surr_texts = [
                # 解码一行。
                self.tokenizer.decode(
                    # 这一行的参数。
                    surr, skip_special_tokens=skip, spaces_between_special_tokens=space
                )
                # 每行一次。
                for surr, skip, space in zip(surr_ids, skip_list, space_list)
            ]
            # 同样处理另一串。
            read_texts = [
                # 解码一行。
                self.tokenizer.decode(
                    # 这一行的参数。
                    read, skip_special_tokens=skip, spaces_between_special_tokens=space
                )
                # 每行一次。
                for read, skip, space in zip(read_ids, skip_list, space_list)
            ]

        # 第 3 段：逐行相减得到新增文本。半个字符怎么处理，见 DetokenizeState.step。
        # 每行新增的文本。
        # Incremental decoding
        output_strs = []
        # 逐行处理。
        for i in range(bs):
            # 取出这一行的状态。
            s = states[i]
            # 没有状态，
            if s is None:
                # 输出空字符串占位。
                output_strs.append("")
                # 处理下一行。
                continue
            # 结束原因，没结束时是 None。
            finished_reason = recv_obj.finished_reasons[i]
            # [状态] 请求结束，从表里删掉它的进度。手里的 s 还能用来算最后一段。
            if finished_reason is not None:
                # 不释放的话，表会越来越大。
                self.detokenize_state_table.release(recv_obj.rids[i])
            # 算出新增文本，放进结果。
            output_strs.append(
                # 推进这个请求的进度。
                s.step(
                    # 按字节补全的工具，可能是 None。
                    byte_recovery=self.byte_recovery,
                    # 上下文 + 新 token 的文本。
                    read_text=read_texts[i],
                    # 只有上下文的文本。
                    surr_text=surr_texts[i],
                    # 结束原因。
                    finished_reason=finished_reason,
                    # 去掉停止词的函数。
                    trim_matched_stop=self.trim_matched_stop,
                )
            )

        # 与输入的行一一对应。
        return output_strs

    # [略过] 把张量转成 base64 文本，才能放进 JSON。在这里做，可以减轻主进程的负担。
    @staticmethod
    def _b64_encode_per_request(
        data_list: Optional[List[Optional[torch.Tensor]]],
    ) -> Optional[List[Optional[str]]]:
        """Encode a per-request list of tensors as base64 strings, off the
        tokenizer hot path. Returns None when the input is None; per-item None
        stays None.
        """
        # 用户没有要求，整列都是 None。
        if data_list is None:
            # 不用处理。
            return None
        # 逐个请求转换。
        return [
            (
                # 张量 → 字节 → base64 文本。
                pybase64.b64encode(item.numpy().tobytes()).decode("utf-8")
                # 这个请求有数据才转，
                if item is not None
                # 没有就保持 None。
                else None
            )
            # 每个请求一份。
            for item in data_list
        ]

    # [略过] 多个分词进程时，算出每行结果该送回哪一个。
    @staticmethod
    def _route_rows(
        recv_obj: BatchTokenIDOutput, headers: List[Optional[DetokenizeHeader]]
    ) -> List[Optional[str]]:
        # 先用解码参数里记住的地址。
        ipcs = [
            # 没有解码参数就是 None。
            None if header is None else header.http_worker_ipc for header in headers
        ]
        # 这批消息自己带的地址。
        own_ipcs = recv_obj.http_worker_ipcs
        # 有的话，
        if own_ipcs is not None:
            # 逐行查看，
            # A row's own route wins: the stored header may be missing (evicted)
            # or another request's (one rid in flight on two workers).
            for i, ipc in enumerate(own_ipcs):
                # 这一行带了地址，
                if ipc is not None:
                    # 就以它为准。
                    ipcs[i] = ipc
        # 与输入的行一一对应。
        return ipcs

    # 【干什么】处理一批 token：更新进度 → 解码 → 组装 BatchStrOutput。
    # 怎么读：返回语句虽长，几乎都是原样照抄，真正新增的只有 output_strs。
    def handle_batch_token_id_out(self, recv_obj: BatchTokenIDOutput):
        # [略过] 测试用：故意改错结果，检验检测机制是否有效。
        maybe_perturb_batch_token_id_out(recv_obj)
        # 把新 token 追加到各请求的进度里。
        states = self._update_detokenize_states(recv_obj)
        # 取出每个请求的解码参数。
        headers = [None if s is None else s.header for s in states]
        # [略过] beam search。
        # 默认不是。
        # Beam decoding is additive: a batch may mix beam leaders with normal
        # requests, so every item still goes through the standard decode.
        if is_beam_search_batch(recv_obj):
            # 单独解码 beam search 的各条结果。
            decode_beam_search_output(
                # 整批数据，结果直接写回里面。
                recv_obj,
                # 解码参数。
                headers,
                # 分词器。
                tokenizer=self.tokenizer,
                # 是否关闭批量解码。
                disable_batch_decode=self.disable_tokenizer_batch_decode,
                # 去掉停止词的函数。
                trim_matched_stop=self.trim_matched_stop,
            )
        # 得到每行新增的文本。
        # If handling idle batch, set output_strs to [].
        output_strs = (
            # 核心步骤：增量解码。
            self._decode_batch_token_id_output(recv_obj, states)
            # 有数据才解码；空批次只是用来通报"我还活着"，
            if len(recv_obj.rids) > 0
            # 没有文本。
            else []
        )
        # [略过] MoE 专家信息转成文本。
        routed_experts = self._b64_encode_per_request(recv_obj.routed_experts)
        # [略过] 稀疏注意力信息转成文本。
        indexer_topk = self._b64_encode_per_request(recv_obj.indexer_topk)
        # 组装发给主进程的消息。
        return BatchStrOutput(
            # 原样转发：每个请求的编号。
            rids=recv_obj.rids,
            # 每行结果该送回哪个分词进程。
            http_worker_ipcs=self._route_rows(recv_obj, headers),
            # 原样转发：每个请求的结束原因。
            finished_reasons=recv_obj.finished_reasons,
            # 新增的文本，本进程的主要成果。
            output_strs=output_strs,
            # 原样转发：所有请求新增的 token，首尾相连放在一个数组里。
            output_ids_flat=recv_obj.output_ids_flat,
            # 原样转发：每个请求在上面数组里的起止位置，长度比请求数多 1。
            output_ids_offsets=recv_obj.output_ids_offsets,
            # 原样转发：每个请求用于思考的 token 数。
            reasoning_tokens=recv_obj.reasoning_tokens,
            # 原样转发：每个请求到目前为止总共生成了多少个 token。
            completion_tokens=recv_obj.completion_tokens,
            # 原样转发：每个请求的统计信息。
            request_stats=recv_obj.request_stats,
            # 原样转发：投机解码的验证次数。
            spec_verify_ct=recv_obj.spec_verify_ct,
            # 原样转发：投机解码：总共有多少个草稿 token 被接受。
            spec_num_correct_drafts=recv_obj.spec_num_correct_drafts,
            # 原样转发：投机解码：各步的 block accept 长度之和，个别算法才用。
            spec_num_block_accept_tokens=recv_obj.spec_num_block_accept_tokens,
            # 原样转发：投机解码：各步的长度上限之和，个别算法才用。
            spec_num_cap_tokens=recv_obj.spec_num_cap_tokens,
            # 原样转发：投机解码：第 k 项 = 有多少步恰好接受了 k 个草稿 token。
            spec_correct_drafts_histogram=recv_obj.spec_correct_drafts_histogram,
            # 原样转发：投机解码：第 k 项 = 有多少步的长度上限是 k。
            spec_cap_lens_histogram=recv_obj.spec_cap_lens_histogram,
            # 原样转发：prompt 部分每个 token 的概率值。
            input_token_logprobs_val=recv_obj.input_token_logprobs_val,
            # 原样转发：与上一行对应的 token id。
            input_token_logprobs_idx=recv_obj.input_token_logprobs_idx,
            # 原样转发：生成部分每个 token 的概率值。
            output_token_logprobs_val=recv_obj.output_token_logprobs_val,
            # 原样转发：与上一行对应的 token id。
            output_token_logprobs_idx=recv_obj.output_token_logprobs_idx,
            # 原样转发：prompt 部分，每个位置概率最高的几个 token 的概率值。
            input_top_logprobs_val=recv_obj.input_top_logprobs_val,
            # 原样转发：与上一行对应的 token id。
            input_top_logprobs_idx=recv_obj.input_top_logprobs_idx,
            # 原样转发：prompt 部分前几名的概率值，用压平的数组存放，传输更快。
            input_top_logprobs_val_flat=recv_obj.input_top_logprobs_val_flat,
            # 原样转发：与上一行对应的 token id。
            input_top_logprobs_idx_flat=recv_obj.input_top_logprobs_idx_flat,
            # 原样转发：开头有几个位置没有概率值，例如第一个 token。
            input_top_logprobs_flat_null_prefix=recv_obj.input_top_logprobs_flat_null_prefix,
            # 原样转发：生成部分，每个位置概率最高的几个 token 的概率值。
            output_top_logprobs_val=recv_obj.output_top_logprobs_val,
            # 原样转发：与上一行对应的 token id。
            output_top_logprobs_idx=recv_obj.output_top_logprobs_idx,
            # 原样转发：prompt 部分，用户指定的那几个 token 的概率值。
            input_token_ids_logprobs_val=recv_obj.input_token_ids_logprobs_val,
            # 原样转发：与上一行对应的 token id。
            input_token_ids_logprobs_idx=recv_obj.input_token_ids_logprobs_idx,
            # 原样转发：生成部分，用户指定的那几个 token 的概率值。
            output_token_ids_logprobs_val=recv_obj.output_token_ids_logprobs_val,
            # 原样转发：与上一行对应的 token id。
            output_token_ids_logprobs_idx=recv_obj.output_token_ids_logprobs_idx,
            # 原样转发：每个请求的熵，数值越大表示模型越不确定。
            output_token_entropy_val=recv_obj.output_token_entropy_val,
            # 原样转发：每一步有哪些候选 token。
            output_token_sampling_mask=recv_obj.output_token_sampling_mask,
            # 原样转发：模型内部的隐藏状态，用户要求时才有。
            output_hidden_states=recv_obj.output_hidden_states,
            # 已转成 base64 文本的专家信息。
            routed_experts=routed_experts,
            # 已转成 base64 文本的稀疏注意力信息。
            indexer_topk=indexer_topk,
            # 原样转发：自定义附加信息，用 pickle 打包。
            customized_info=recv_obj.customized_info,
            # 不往下传，直接填 None。
            placeholder_tokens_idx=None,
            # 同上。
            placeholder_tokens_val=None,
            # 原样转发：每一段输出用的是哪个版本的权重。
            weight_versions=recv_obj.weight_versions,
            # 原样转发：PD 分离时，prefill 端用的权重版本。
            prefill_weight_versions=recv_obj.prefill_weight_versions,
            # 原样转发：采样时用的是训练到第几步的权重。
            token_steps=recv_obj.token_steps,
            # 原样转发：beam search 的结果；普通请求是 None。
            beam_search_output=recv_obj.beam_search_output,
            # 原样转发：每个请求由哪一份 DP 副本处理。
            dp_ranks=recv_obj.dp_ranks,
        )

    # 【干什么】请求在别处结束了（没有走输出流程），释放它的进度。
    def handle_detokenize_release_req(self, recv_req: DetokenizeReleaseReq):
        # 从表里删掉。没有返回值，所以 event_loop 不会发送回复。
        self.detokenize_state_table.release(recv_req.rid)

    # [略过] 整理内存。
    def handle_freeze_gc_req(self, recv_req: FreezeGCReq):
        # 把现有对象移出垃圾回收的检查范围，减少停顿。
        freeze_gc("Detokenizer Manager", recv_req.gc_threshold)
        # 不需要回复。
        return None

    # [略过] 运行中修改日志级别。
    def handle_configure_logging_req(self, recv_req: ConfigureLoggingReq):
        # 指定了级别才改。
        if recv_req.log_level is not None:
            # 立刻生效。
            logging.getLogger().setLevel(recv_req.log_level.upper())


# 【干什么】反分词子进程的入口。
# 【何时被调用】engine.py 的 _launch_detokenizer_subprocesses 启动进程后执行。
# 怎么读：和 run_scheduler_process 是同一个套路：
#        改进程名 → 在本进程 publish 配置 → 建对象 → 进循环。
#        出异常就给父进程发 SIGQUIT。
def run_detokenizer_process(
    # 启动参数。
    server_args: ServerArgs,
    # 通信地址。
    port_args: PortArgs,
    # 可以换成自定义的类。
    detokenizer_manager_class=DetokenizerManager,
):
    # 父进程死了，自己也退出。
    kill_itself_when_parent_died()
    # 改进程名，用 ps 能看到。
    setproctitle.setproctitle("sglang::detokenizer")
    # 加载插件。
    load_plugins()
    # 设置日志格式。
    configure_logger(server_args)
    # 在本进程发布配置，角色是 detokenizer。
    publish(server_args, role="detokenizer")
    # 记下父进程，崩溃时要给它发信号。
    parent_process = psutil.Process().parent()

    # 先设为 None，出错时才能判断有没有建好。
    manager = None
    try:
        # 创建对象，里面会加载分词器、建立连接。
        manager = detokenizer_manager_class(server_args, port_args)
        # 默认只有一个分词进程，
        if get_serving().tokenizer_worker_num == 1:
            # 进入主循环，不再返回。
            manager.event_loop()
        else:
            # [略过] 多个分词进程时用另一个循环，会把结果送回各自的进程。
            manager.multi_http_worker_event_loop()
    # 出现任何异常都算崩溃。
    except Exception:
        logger.error(f"DetokenizerManager hit an exception: {traceback.format_exc()}")
        # 对象已经建好，
        if manager is not None:
            # 就关掉与各分词进程的连接。
            manager.maybe_clear_socket_mapping()
        # 通知父进程关闭整个引擎。
        parent_process.send_signal(signal.SIGQUIT)
