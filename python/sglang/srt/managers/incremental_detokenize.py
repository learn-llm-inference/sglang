# ============================================================
# 【这个文件管什么】边生成边解码：记住每个请求解码到哪里，每次只吐出新增的文本。
# 【在全局的位置】DetokenizerManager._decode_batch_token_id_output 调用它
# 【对照 nano-vllm】没有对应物。nano-vllm 等全部生成完才解码一次。
# 【建议阅读顺序】DetokenizeState → decode_inputs → step
# ============================================================
"""The detokenizer's incremental decoding: the DetokenizeHeader the scheduler
builds and sends on a request's first output, and the per-request state, kept
by rid, that turns each row's output ids into text."""

from __future__ import annotations

import logging
from array import array
from collections import OrderedDict
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

import msgspec

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.utils.byte_level import ByteLevelRecovery

logger = logging.getLogger(__name__)


PROMPT_TAIL_LEN = 5

DETOKENIZER_MAX_STATES = envs.SGLANG_DETOKENIZER_MAX_STATES.get()


# 【干什么】判断一个字符是不是汉字。参数 cp 是字符的 Unicode 编号。
# [例] "你" 的编号是 0x4F60，在第一个范围里 → True
def _is_chinese_char(cp: int):
    """Checks whether CP is the codepoint of a CJK character."""
    # 落在下面任意一个范围里，就是汉字。
    # This defines a "chinese character" as anything in the CJK Unicode block:
    #   https://en.wikipedia.org/wiki/CJK_Unified_Ideographs_(Unicode_block)
    #
    # Note that the CJK Unicode block is NOT all Japanese and Korean characters,
    # despite its name. The modern Korean Hangul alphabet is a different block,
    # as is Japanese Hiragana and Katakana. Those alphabets are used to write
    # space-separated words, so they are not treated specially and handled
    # like the all of the other languages.
    if (
        # 最常用的汉字都在这里。
        (cp >= 0x4E00 and cp <= 0x9FFF)
        # 扩展 A 区，较少见的字。
        or (cp >= 0x3400 and cp <= 0x4DBF)  #
        # 扩展 B 区，生僻字。
        or (cp >= 0x20000 and cp <= 0x2A6DF)  #
        # 扩展 C 区。
        or (cp >= 0x2A700 and cp <= 0x2B73F)  #
        # 扩展 D 区。
        or (cp >= 0x2B740 and cp <= 0x2B81F)  #
        # 扩展 E 区。
        or (cp >= 0x2B820 and cp <= 0x2CEAF)  #
        # 兼容汉字。
        or (cp >= 0xF900 and cp <= 0xFAFF)
        # 兼容汉字的补充。
        or (cp >= 0x2F800 and cp <= 0x2FA1F)  #
    ):  #
        # 是汉字。
        return True

    # 不是汉字。
    return False


# 【干什么】从一段还没定下来的文本里，挑出"肯定不会再变"的部分。
# [例] "Hello wor" → "Hello "，因为 wor 后面可能还有字母
# [例] "你好" → "你好"，汉字不需要等后面的内容
def find_printable_text(text: str):
    """Returns the longest printable substring of text that contains only entire words."""
    # Borrowed from https://github.com/huggingface/transformers/blob/061580c82c2db1de9139528243e105953793f7a2/src/transformers/generation/streamers.py#L99

    # 以换行结尾，说明这一行已经完整。
    # After the symbol for a new line, we flush the cache.
    if text.endswith("\n"):
        # 全部可以输出。
        return text
    # 最后一个字符是汉字，不会和后面的内容连成一个词。
    # If the last token is a CJK character, we print the characters.
    elif len(text) > 0 and _is_chinese_char(ord(text[-1])):
        # 全部可以输出。
        return text
    # 倒数第二个是汉字，只有最后一个字符还不确定。
    # Otherwise if the penultimate token is a CJK character, we print the characters except for the last one.
    elif len(text) > 1 and _is_chinese_char(ord(text[-2])):
        # 留下最后一个，其余输出。
        return text[:-1]
    # Otherwise, prints until the last space char (simple heuristic to avoid printing incomplete words,
    # which may change with the subsequent token -- there are probably smarter ways to do this!)
    else:
        # 其他情况，输出到最后一个空格为止。没有空格时 rfind 返回 -1，结果是空字符串。
        return text[: text.rfind(" ") + 1]


# 【一句话】一个请求的解码参数，随它的第一条输出发来，之后不再重复发送。
# 【谁创建，活多久】调度器创建；反分词进程存着，直到请求结束。
class DetokenizeHeader(
    msgspec.Struct, frozen=True, kw_only=True, array_like=True, gc=False
):
    """A request's detokenization inputs. The scheduler sends it on the request's
    first output only; the detokenizer keeps it for the request's lifetime and
    decodes each row, the first included, from that row's output_ids."""

    # prompt 最后几个 token，解码第一批输出时当作上下文。
    # The prompt tail decoded ahead of the output as context; the output text
    # starts after it.
    prompt_tail_ids: array
    # 是否跳过特殊 token，例如 <eos>。
    skip_special_tokens: bool
    # 是否在特殊 token 之间加空格。
    spaces_between_special_tokens: bool
    # 是否保留停止词。
    no_stop_trim: bool
    # [略过] 结果送回哪个分词进程，只有一个时是 None。
    http_worker_ipc: Optional[str]


# 【干什么】由调度器调用，为一个请求准备解码参数。
def build_detokenize_header(
    # [略过] output_prefix_len：开头有几个 token 不算作回答，默认 0。
    req: Req, *, output_prefix_len: int = 0
) -> DetokenizeHeader:
    # prompt 的 token。
    prompt_ids = req.origin_input_ids_unpadded
    # 从倒数第 5 个开始（PROMPT_TAIL_LEN = 5）；prompt 不够长就从 0 开始。
    surr_offset = max(len(prompt_ids) - PROMPT_TAIL_LEN, 0)
    # 取出结尾这几个。
    prompt_tail_ids = prompt_ids[surr_offset:]
    # 有要跳过的输出 token。
    if output_prefix_len:
        # 换成可以往后追加的整数数组。
        # tokens skipped before the first emission still provide decoding
        # context, but must not become part of the answer
        prompt_tail_ids = array("q", prompt_tail_ids)
        # 把它们也当作上下文，这样解码准确，又不会出现在回答里。
        prompt_tail_ids.extend(req.output_ids[:output_prefix_len])
    # 这个请求的采样参数。
    sampling_params = req.sampling_params
    # 打包返回。
    return DetokenizeHeader(
        # prompt 结尾的 token。
        prompt_tail_ids=prompt_tail_ids,
        # 以下三项来自用户的采样参数。
        skip_special_tokens=sampling_params.skip_special_tokens,
        spaces_between_special_tokens=sampling_params.spaces_between_special_tokens,
        no_stop_trim=sampling_params.no_stop_trim,
        # 结果送回哪里。
        http_worker_ipc=req.http_worker_ipc,
    )


# 【干什么】把不合法的 token id 换成 0，防止解码时报错。
# [例] 词表大小 100：[5, -101, 200] → [5, 0, 0]
def _clamp_decode_ids(ids: List[int], vocab_size: Optional[int]) -> List[int]:
    """Map out-of-range token ids to 0 so the tokenizer can decode them.

    Multimodal placeholder ids (e.g. Inkling's negative -101/-102, or radix-cache
    pad-value hashes) are not real vocab tokens; tiktoken-style backends raise
    OverflowError on negative / out-of-range ids. These only appear in the
    surrogate-context prefix (before read_offset) and carry no text, and the clamp
    is applied identically to surr_ids and read_ids, so the incremental
    (read-minus-surr) output text is unchanged.
    """
    # 词表大小；不知道时是 None，表示不检查上限。
    hi = vocab_size if vocab_size else None
    # 不小于 0，并且小于词表大小，才保留原值。
    return [t if (0 <= t and (hi is None or t < hi)) else 0 for t in ids]


# 【一句话】一个请求的解码进度。
# 【谁创建，活多久】收到该请求的第一条输出时创建，请求结束时删除。
# 【关键字段】
#   decode_ids    prompt 结尾几个 token + 目前收到的全部输出 token
#   surr_offset   上下文从哪里开始（下图位置 1）
#   read_offset   哪里开始是还没输出的（下图位置 2）
#   sent_offset   已经发出去多少个字符
class DetokenizeState(msgspec.Struct):
    """Store the status of incremental decoding."""

    # prompt 结尾的几个 token，加上目前收到的所有输出 token。
    # ----- | --------- read_ids -------|
    # ----- |   surr_ids  |
    # xxxxx | xxxxxxxxxxx | xxxxxxxxxxx |
    # ----- ^ ----------- ^ ----------- ^
    # ----- 1 ----------- 2 ----------- 3
    # 1: surr_offset
    # 2: read_offset
    # 3: last token
    decode_ids: List[int]
    # 上下文从哪里开始（图中位置 1）。
    surr_offset: int
    # 还没输出的内容从哪里开始（图中位置 2）。
    read_offset: int
    # 解码参数。
    header: DetokenizeHeader
    # 目前收到了多少个输出 token，用来检查有没有漏收。
    # Output ids received so far; a non-beam row's completion_tokens is this
    # plus the row's output ids.
    num_received_ids: int = 0
    # 已经发出去多少个字符。
    # Offset that's sent to tokenizer for incremental update.
    sent_offset: int = 0
    # 已经定下来的完整文本。
    decoded_text: str = ""
    # 已经定下来的文本有多长。单独记下，不用每次都去拼。
    decoded_text_len: int = 0
    # 已经定下来、但还没拼进 decoded_text 的小段。
    # 看起来是共用的可变默认值，但 msgspec 会为每个对象复制一份，是安全的。
    decoded_text_chunks: List[str] = []

    # 【干什么】用解码参数新建一份进度。
    @classmethod
    def from_header(
        cls, *, header: DetokenizeHeader, vocab_size: Optional[int]
    ) -> DetokenizeState:
        # 创建对象。
        return cls(
            # 一开始只有 prompt 的结尾。
            decode_ids=_clamp_decode_ids(header.prompt_tail_ids, vocab_size),
            # 上下文从头开始。
            surr_offset=0,
            # 新内容从 prompt 结尾之后开始。
            # [例] prompt 结尾有 5 个 token → read_offset = 5
            read_offset=len(header.prompt_tail_ids),
            # 存下解码参数。
            header=header,
        )

    # 【干什么】追加一批新 token，顺便检查有没有漏收。
    def append_row(
        self,
        *,
        # 编号，报错时显示。
        rid: str,
        # 这次新增的 token。
        output_ids: List[int],
        # 调度器说总共有多少个。
        completion_tokens: int,
        # [略过] 是不是 beam search。
        is_beam: bool,
        # 词表大小。
        vocab_size: Optional[int],
    ) -> None:
        # 普通请求，
        if not is_beam:
            # 检查数量是否对得上。
            self._check_continuity(
                # 编号。
                rid=rid,
                # 之前收到了多少。
                num_received=self.num_received_ids,
                # 这次新增了多少。
                num_new=len(output_ids),
                # 调度器说的总数。
                completion_tokens=completion_tokens,
            )
            # 以调度器的数字为准。
            # Resync to the scheduler's count; the two differ only after an alarm.
            self.num_received_ids = completion_tokens
        else:
            # [略过] beam search 的总数含义不同，只能自己累加。
            # A beam row's completion_tokens counts its returned sequences.
            self.num_received_ids += len(output_ids)
        # 过滤后，追加到末尾。
        self.decode_ids.extend(_clamp_decode_ids(output_ids, vocab_size))

    # 【干什么】检查"已有 + 新增 = 总数"。
    # [例] 已有 3，新增 2，总数 5 → 正确；总数 6 → 漏了一个
    @staticmethod
    def _check_continuity(
        *, rid: str, num_received: int, num_new: int, completion_tokens: int
    ) -> None:
        # 对不上。
        if num_received + num_new != completion_tokens:
            # 拼出错误信息。
            # Outside CI an alarm only: the row is still decoded and routed.
            msg = (
                f"Output ids of {rid=} do not continue the "
                f"{num_received} received: {num_new} new for "
                f"{completion_tokens} in all."
            )
            # 自动测试环境里直接报错，尽早发现问题。
            if envs.SGLANG_IS_IN_CI.get():
                # 抛出异常。
                raise RuntimeError(msg)
            logger.warning(msg)

    # 【干什么】准备好要解码的两串 token。
    def decode_inputs(
        self, *, finished_reason: Optional[Dict], trim_matched_stop: Callable
    ) -> Tuple[List[int], List[int]]:
        """The (read_ids, surr_ids) this row decodes."""
        # 上下文 + 新 token。请求结束时，去掉末尾的停止 token。
        read_ids = trim_matched_stop(
            # 从位置 1 一直到末尾。
            self.decode_ids[self.surr_offset :],
            # 没结束时是 None，不会去掉任何东西。
            finished_reason,
            # 用户要求保留就不去掉。
            self.header.no_stop_trim,
        )
        # 只有上下文：从位置 1 到位置 2。
        surr_ids = self.decode_ids[self.surr_offset : self.read_offset]
        # 返回两串。
        return read_ids, surr_ids

    # 【干什么】根据两次解码的结果，决定这次发出哪些文本，并推进位置。
    # 【输入 / 输出】read_text = 上下文 + 新 token 的文本；surr_text = 仅上下文的文本。
    # 【副作用】更新 surr_offset、read_offset、sent_offset。
    #
    # [例] 假设"你"由 3 个 token（a b c）拼成，byte_recovery 为 None：
    #        收到 a → 新文本 "\ufffd"，不完整 → 发 ""，两个 offset 不动
    #        收到 b → 重新解码 a b，仍不完整   → 发 ""，两个 offset 不动
    #        收到 c → 解码 a b c 得到 "你"      → 发 "你"，两个 offset 前移
    #      位置不动，下次就会带着这些 token 重新解码，直到凑成完整的字。
    def step(
        self,
        *,
        # 上下文 + 新 token 解码出的文本。
        read_text: str,
        # 只有上下文解码出的文本。
        surr_text: str,
        # 结束原因，没结束时是 None。
        finished_reason: Optional[Dict],
        # 去掉停止词的函数。
        trim_matched_stop: Callable,
        # 按字节补全的工具，可能是 None。
        byte_recovery: ByteLevelRecovery | None = None,
    ) -> str:
        """Advance by one row's decoded texts; return the text to send."""
        # 两次解码相减，得到新增文本。
        new_text = read_text[len(surr_text) :]
        # 还在生成中。
        if finished_reason is None:
            # 之前提前发出去、但还没定下来的字符数。这次要跳过，避免重复发送。
            # Streaming. Invariant: sent_offset >= decoded_text_len. The
            # gap (`pending`) is "printable but uncommitted" text emitted
            # in a prior "�" recovery step; we skip it from this step's
            # emission so we don't double-send.
            pending = self.sent_offset - self.decoded_text_len
            # 情况一：结尾是完整的字符，全部发出，位置前移。
            if new_text and not new_text.endswith("�"):
                # 把新文本定下来。
                # Clean text: commit to decoded_text and advance offsets.
                self.append_decoded_text(new_text)
                # 上下文的起点移到原来的位置 2。
                self.surr_offset = self.read_offset
                # 位置 2 移到末尾，表示全部都输出了。
                # [状态] surr, read: 0, 5 → 5, 7（假设新增了 2 个 token）
                self.read_offset = len(self.decode_ids)
                # 发出的字符数与定下来的长度对齐。
                self.sent_offset = self.decoded_text_len
                # 跳过已经发过的部分，返回剩下的。
                return new_text[pending:] if pending else new_text
            # 情况二：结尾是半个字符，且分词器支持按字节拆开。只留下残缺的几个字节等下次，
            #         前面完整的部分立即发出。
            elif byte_recovery is not None:
                # 找出末尾残缺的那几个字节，换成等价的 token id。
                # Only a truncated suffix can change on the next row. Keep its
                # equivalent byte IDs private to decoding, leaving the received
                # token count intact for continuity checks.
                carry = byte_recovery.tail_ids(
                    # 只从还没输出的部分里找。
                    self.decode_ids, self.read_offset, self.header.skip_special_tokens
                )
                # 有残缺就去掉最后的乱码符号，前面都是完整的；没有残缺就全部保留。
                stable = new_text[:-1] if carry else new_text
                # 把完整的部分定下来。
                self.append_decoded_text(stable)
                # 发出的字符数同步更新。
                self.sent_offset = self.decoded_text_len
                # 只留下残缺的字节，等下次的新 token 来补全。
                self.decode_ids = carry
                # 从头开始：没有上下文，全部都是待解码的内容。
                self.surr_offset = self.read_offset = 0
                # 跳过已经发过的部分，返回剩下的。
                return stable[pending:] if pending else stable
            else:
                # 情况三：结尾是半个字符，又不能按字节拆。只发能确定不会再变的部分，
                #         位置不动，下次重新解码。
                # 只挑出肯定不会再变的部分。
                # Incomplete UTF-8: emit the printable prefix only; do not
                # commit (token offsets stay so the next iteration retries
                # with more tokens).
                printable = find_printable_text(new_text)
                # 记下发到哪里。注意没有调用 append_decoded_text，内容还没定下来。
                self.sent_offset = self.decoded_text_len + len(printable)
                # 跳过已经发过的部分，返回剩下的。
                return printable[pending:] if pending else printable

        # 请求结束：不再等了，把剩余文本全部发出，并去掉停止词。
        # 得到最终的完整文本。
        # Finished: materialize once, trim the matched stop, emit the tail.
        output_str = trim_matched_stop(
            # 已经定下来的，加上最后这一段。
            self.get_decoded_text() + new_text,
            # 结束原因，里面有触发结束的停止词。
            finished_reason,
            # 是否保留停止词。
            self.header.no_stop_trim,
        )
        # 去掉之前已经发过的，只发剩下的。
        incremental_output = output_str[self.sent_offset :]
        # 更新已发出的长度。
        self.sent_offset = len(output_str)
        # 返回最后一段。
        return incremental_output

    # 【干什么】把一段文本定下来。
    def append_decoded_text(self, text: str):
        # 空字符串不用处理。
        if text:
            # 先放进列表，不拼接，省时间。
            self.decoded_text_chunks.append(text)
            # 长度立刻更新。
            self.decoded_text_len += len(text)

    # 【干什么】需要完整文本时才拼接。只有请求结束时才会调用。
    def get_decoded_text(self) -> str:
        # 有还没拼的小段，
        if self.decoded_text_chunks:
            # 一次性拼好。
            self.decoded_text += "".join(self.decoded_text_chunks)
            # 清空，避免重复拼。
            self.decoded_text_chunks.clear()
        # 返回完整文本。
        return self.decoded_text


# 【一句话】有容量上限的字典，满了就挤掉最早放进去的。
class LimitedCapacityDict(OrderedDict):
    # capacity 是最多存多少项。
    def __init__(self, capacity: int, *args, **kwargs):
        # 其余参数交给父类 OrderedDict，它会记住放入的先后顺序。
        super().__init__(*args, **kwargs)
        # 记下上限。
        self.capacity = capacity

    # 【干什么】写入时先检查有没有满。
    def __setitem__(self, key, value):
        # 已经满了，
        if len(self) >= self.capacity:
            # 删掉最早的一项。last=False 表示从开头删。
            # Remove the oldest element (first item in the dict)
            self.popitem(last=False)
        # 再放入新的。
        # Set the new item
        super().__setitem__(key, value)


# 【一句话】所有请求的解码进度表：编号 → DetokenizeState。
# 【谁创建，活多久】DetokenizerManager 初始化时创建，与进程同寿命。
class DetokenizeStateTable:
    """The detokenizer's DetokenizeState by rid: started by a request's
    DetokenizeHeader, released by its finished row or a DetokenizeReleaseReq;
    past capacity, the oldest is evicted."""

    # 【干什么】建一张空表。
    def __init__(self, capacity: int):
        # 有上限，防止异常情况下无限变大。
        self._states = LimitedCapacityDict(capacity=capacity)

    # 【干什么】请求的第一条输出到了，新建一份进度。
    def start(
        self, *, rid: str, header: DetokenizeHeader, vocab_size: Optional[int]
    ) -> DetokenizeState:
        # 如果有同名的旧进度，先删掉。
        # A request's first output; it replaces any stale state of a reused rid.
        self._states.pop(rid, None)
        # 用解码参数创建新的进度。
        s = DetokenizeState.from_header(header=header, vocab_size=vocab_size)
        # 放进表里。
        self._states[rid] = s
        # 返回给调用者直接使用。
        return s

    # 【干什么】查找进度，找不到返回 None。
    def get(self, rid: str) -> Optional[DetokenizeState]:
        # 不会抛异常。
        return self._states.get(rid)

    # 【干什么】请求结束，删掉它的进度。
    def release(self, rid: str) -> None:
        # 第二个参数 None 表示：本来就没有也不报错。
        self._states.pop(rid, None)
