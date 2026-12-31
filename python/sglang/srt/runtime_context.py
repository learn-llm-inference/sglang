# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# Copyright 2023-2026 SGLang Team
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
# 【这个文件管什么】每个进程的全局配置：publish() 装进来，get_xxx() 读出去。
# 【在全局的位置】各进程启动时 publish 一次，之后几乎所有代码都从这里读配置
# 【对照 nano-vllm】对应 Config 数据类，但不用层层传参。
# 【建议阅读顺序】publish → get_schedule() 等读取函数
# 【第一遍可跳过】其余大部分内容（override、record 模式、流与缓冲区管理）
# ============================================================
"""Process-wide configuration, parallel state, flags, and resources.

``get_server_args()`` retains the raw input for diagnostics. Namespace
accessors such as ``get_exec()`` return resolved configuration published
from declarations; ``RuntimeContext.override`` changes those bags.
``get_parallel()`` also exposes ranks and process groups, with scoped and
permanent overrides taking precedence over published values.

``get_flags()`` holds mutable runtime state; ``get_resources()`` owns process
handles, and ``get_forward()`` holds per-forward state.
"""

from __future__ import annotations

import functools
import logging
import math
import os
import sys
from contextlib import contextmanager
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Dict, Optional

import msgspec

from sglang.srt.arg_groups.prefill_buffer_ceiling import prefill_buffer_ceiling_of

if TYPE_CHECKING:
    from sglang.srt.model_executor.runner_utils.pool import GraphPoolBorrowState
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


# 【干什么】列出所有"并行"类的配置字段名。lru_cache：只算一次，以后直接用结果。
@functools.lru_cache(maxsize=1)
def _parallel_config_leaves() -> frozenset:
    """Return configured parallel field names, including before publication."""
    from sglang.srt.arg_groups.arg_utils import namespace_of
    from sglang.srt.server_args import ServerArgs

    # frozenset 是不能修改的集合。
    return frozenset(
        field
        for field, path in namespace_of(ServerArgs).items()
        if path.split(".")[0] == "parallel"
    )


# 【干什么】同上，再加上由程序推算出来的字段（例如各种编号）。
@functools.lru_cache(maxsize=1)
def _parallel_fields() -> frozenset:
    """Return configured and derived parallel names accepted by overrides."""
    from sglang.srt.arg_groups.arg_utils import Derived
    from sglang.srt.arg_groups.fields.parallel import Parallel

    # 找出声明为 Derived（推算得来）的字段名。
    derived = {
        name for name, decl in vars(Parallel).items() if isinstance(decl, Derived)
    }
    # 两部分合在一起。
    return frozenset(_parallel_config_leaves() | derived)


# 【干什么】算出注意力层的 TP 组有几张卡。
# [例] tp_size=8，分成 2 个 DP 组，不开 CP → 8 // 2 // 1 = 4
def derive_attn_tp_size(*, tp_size: int, attn_cp_size: int, attn_dp_size: int) -> int:
    """Return the attention-TP width: what is left of the TP group after the
    attention-DP and attention-CP dimensions."""
    # 总卡数除以 DP 组数，再除以 CP 组数。
    return tp_size // attn_dp_size // attn_cp_size


# 【干什么】由 TP 编号算出：我在注意力组里排第几，属于第几个 DP 组。
# [图] 8 张卡，2 个 DP 组，每组 4 张：
#      tp_rank       0 1 2 3 | 4 5 6 7
#      attn_tp_rank  0 1 2 3 | 0 1 2 3   组内编号（取余）
#      attn_dp_rank  0 0 0 0 | 1 1 1 1   第几组（整除）
def derive_attention_ranks(
    # 本卡的 TP 编号、每组的 TP 大小和 CP 大小。
    *, tp_rank: int, attn_tp_size: int, attn_cp_size: int
) -> tuple:
    """Return (attn_tp_rank, attn_dp_rank) for a process at ``tp_rank``.

    The rank layout is (dp, cp, tp), with tp changing fastest::

        tp_rank = (attn_dp_rank * attn_cp_size + attn_cp_rank) * attn_tp_size
                  + attn_tp_rank

    Without attention DP the TP group is one attention-DP group, so
    ``attn_dp_rank`` is zero.
    """
    # 取余得到组内编号，整除得到组号。
    return tp_rank % attn_tp_size, tp_rank // (attn_tp_size * attn_cp_size)


# 【干什么】由 PP 编号和 TP 编号算出全局编号。
# [例] tp_size=4，pp_rank=1，tp_rank=2 → 4 × 1 + 2 = 6
def spawn_world_rank(server_args, *, tp_rank: int, pp_rank: int) -> int:
    """Compute the WORLD rank from launcher TP and PP ranks.

    Uses a resolving view because callers may run before ``publish``.
    """
    from sglang.srt.arg_groups.model_override_base import resolving_view

    # 用只读视图看配置，因为此时可能还没有发布。
    cfg = resolving_view(server_args)
    # ep_join_rank_offset 只在弹性扩容时不为 0。
    return cfg.ep_join_rank_offset + cfg.tp_size * pp_rank + tp_rank


# 【干什么】反过来：由一个全局编号，推算出在每种并行里的编号。
# 【何时被调用】publish 里。启动者只需要传一个编号，其余都能算出来。
# 怎么读：每一项都是"整除得到第几组，取余得到组内第几个"。
def derive_spawn_ranks(
    *,
    # 全局编号。
    world_rank: int,
    # TP 组有几张卡。
    tp_size: int,
    # 弹性扩容时的编号偏移，平时是 0。
    ep_join_rank_offset: int,
    # 注意力 CP（上下文并行：把长序列切开分给多张卡）的大小。
    attn_cp_size: int,
    # 注意力 TP 的大小。
    attn_tp_size: int,
    # MoE 层 DP 的大小。
    moe_dp_size: int,
    # MoE 层 EP（专家并行：不同专家放在不同的卡上）的大小。
    moe_ep_size: int,
) -> dict:
    """Derive TP, PP, attention, and MoE ranks without process groups.

    WORLD uses ``rank = ep_join_rank_offset + tp_size * pp_rank + tp_rank``.
    TP groups are contiguous blocks; PP groups are strided by ``tp_size``.
    """
    # 去掉偏移。
    local = world_rank - ep_join_rank_offset
    # 取余得到 TP 编号。
    tp_rank = local % tp_size
    # 返回一个字典。
    return {
        # TP 编号。
        "tp_rank": tp_rank,
        # 整除得到第几段流水线。
        "pp_rank": local // tp_size,
        # CP 编号：先算是第几个 TP 小组，再在 CP 里取余。
        "attn_cp_rank": (tp_rank // attn_tp_size) % attn_cp_size,
        # MoE 的 DP 编号。
        "moe_dp_rank": tp_rank // (tp_size // moe_dp_size),
        # MoE 的 EP 编号：先在 DP 组内取余，再看属于第几个 EP。
        "moe_ep_rank": (
            tp_rank
            % (tp_size // moe_dp_size)
            // (tp_size // moe_dp_size // moe_ep_size)
        ),
        # MoE 的 TP 编号：最小一级的组内编号。
        "moe_tp_rank": tp_rank % (tp_size // moe_dp_size // moe_ep_size),
    }


# 【干什么】由用户配置算出每种并行组的大小。
def derive_parallel_widths(
    *,
    # TP 一共几张卡。
    tp_size: int,
    # 注意力 CP 的大小。
    attn_cp_size: int,
    # 注意力 DP 的大小。
    attn_dp_size: int,
    # MoE EP 的大小。
    moe_ep_size: int,
    # MoE DP 的大小。
    moe_dp_size: int,
    # [略过] 解码阶段的上下文并行（DCP）的大小。
    dcp_size: int,
    # [略过] 是否开启 DCP。
    dcp_enabled: bool,
) -> dict:
    """Derive attention and MoE widths and DCP settings from configuration."""
    # 返回一个字典。
    return {
        # 注意力 DP 的大小，照搬。
        "attn_dp_size": attn_dp_size,
        # 注意力 TP 的大小，用上面的公式算。
        "attn_tp_size": derive_attn_tp_size(
            tp_size=tp_size, attn_cp_size=attn_cp_size, attn_dp_size=attn_dp_size
        ),
        # MoE EP 的大小，照搬。
        "moe_ep_size": moe_ep_size,
        # MoE 的 TP 大小 = 总卡数 ÷ EP ÷ DP。
        "moe_tp_size": tp_size // moe_ep_size // moe_dp_size,
        # [略过] 是否开启 DCP。
        "dcp_enabled": dcp_enabled,
        # [略过] 没开启时大小是 1。
        "attn_dcp_size": dcp_size if dcp_enabled else 1,
    }


# 【干什么】从配置对象里取出需要的字段，交给上面的函数。
def parallel_widths_of(cfg: Any) -> dict:
    """Return derived parallel settings from resolved configuration."""
    # 逐个传入。
    return derive_parallel_widths(
        # TP 大小。
        tp_size=cfg.tp_size,
        # 注意力 CP 大小。
        attn_cp_size=cfg.attn_cp_size,
        # 注意力 DP 大小。
        attn_dp_size=cfg.attn_dp_size,
        # MoE EP 大小。注意配置里的名字是 ep_size。
        moe_ep_size=cfg.ep_size,
        # MoE DP 大小。
        moe_dp_size=cfg.moe_dp_size,
        # [略过] DCP 大小。
        dcp_size=cfg.dcp_size,
        # [略过] 大于 1 就算开启。
        dcp_enabled=cfg.dcp_size > 1,
    )


# 【干什么】启动时一共有多少张卡。
def launch_world_size_of(cfg: Any):
    """Return the initial WORLD width, including existing ranks below a joiner.

    This value remains fixed after elastic scale-up.
    """
    # TP × PP。偏移只在弹性扩容时不为 0。
    return cfg.ep_join_rank_offset + cfg.tp_size * cfg.pp_size


# 【干什么】最多可能有多少张卡（弹性扩容后）。
def max_world_size_of(cfg: Any):
    """Return the WORLD capacity: ``max_ep_size`` or the launch width."""
    # 没设上限就用启动时的数量。
    return cfg.max_ep_size or launch_world_size_of(cfg)


# 【干什么】只取注意力 TP 的大小。下面几个小函数都是取其中一项。
def attn_tp_size_of(cfg: Any):
    """`attn_tp_size`, computed at publish. See `parallel_widths_of`."""
    # 算出全部，再取一项。
    return parallel_widths_of(cfg)["attn_tp_size"]


# 【干什么】是否开启了注意力 DP。
def attn_dp_enabled_of(cfg: Any) -> bool:
    """`attn_dp_enabled`, computed at publish.

    A scale joiner's own group can be one rank wide, but it joins an
    attention-DP deployment and runs its DP-attention paths.
    """
    from sglang.srt.arg_groups.model_override_base import ep_scale_joiner_of

    # DP 大于 1，或者是扩容时新加入的卡。
    return cfg.attn_dp_size > 1 or ep_scale_joiner_of(cfg)


# 【干什么】一共有几份 DP 副本。
def num_dp_ranks_of(cfg: Any) -> int:
    """`num_dp_ranks`, computed at publish: replicas times attention-DP groups.

    DP attention does not run inside replicas, so one of the two is one.
    """
    # 两种 DP 方式不会同时使用，所以其中一个是 1，相乘就行。
    return cfg.dp_size * cfg.attn_dp_size


# [略过] 【干什么】只取 DCP 的大小。
def attn_dcp_size_of(cfg: Any):
    """`attn_dcp_size`, computed at publish. See `parallel_widths_of`."""
    # 算出全部，再取一项。
    return parallel_widths_of(cfg)["attn_dcp_size"]


# 【干什么】只取 MoE EP 的大小。
def moe_ep_size_of(cfg: Any):
    """`moe_ep_size`, computed at publish. See `parallel_widths_of`."""
    # 算出全部，再取一项。
    return parallel_widths_of(cfg)["moe_ep_size"]


# 【干什么】只取 MoE TP 的大小。
def moe_tp_size_of(cfg: Any):
    """`moe_tp_size`, computed at publish. See `parallel_widths_of`."""
    # 算出全部，再取一项。
    return parallel_widths_of(cfg)["moe_tp_size"]


# [略过] 【干什么】是否开启 DCP。
def dcp_enabled_of(cfg: Any):
    """`dcp_enabled`, computed at publish. See `parallel_widths_of`."""
    # 算出全部，再取一项。
    return parallel_widths_of(cfg)["dcp_enabled"]


# 【一句话】启动者告诉子进程"你是谁"的三个编号。
# 【谁创建，活多久】run_scheduler_process 创建，传给 publish 后就不再需要。
class SpawnRanks(msgspec.Struct, frozen=True):
    """Process placement supplied by the launcher.

    ``world_rank`` determines TP, PP, attention, and MoE ranks from the
    configured widths. ``dp_rank`` identifies the replica across separate
    WORLD groups; ``None`` means no data-parallel controller. ``gpu_id`` is
    the assigned device index, or ``None`` for a process without a device.
    """

    # 全局编号。
    world_rank: int
    # 第几份 DP 副本，没有 DP 控制器时是 None。
    dp_rank: Optional[int] = None
    # 用第几张 GPU。
    gpu_id: Optional[int] = None


_RANK_AND_WIDTH = (
    ("tp_rank", "tp_size"),
    ("pp_rank", "pp_size"),
    ("attn_tp_rank", "attn_tp_size"),
    ("attn_dp_rank", "attn_dp_size"),
    ("attn_cp_rank", "attn_cp_size"),
    ("moe_ep_rank", "moe_ep_size"),
)

# MoE-DP may alias a wider attention-CP group, so its configured width
# need not match the group width.
_WIDTH_AND_GROUP = (
    ("tp_size", "tp_group"),
    ("pp_size", "pp_group"),
    ("attn_tp_size", "attn_tp_group"),
    ("attn_cp_size", "attn_cp_group"),
    ("moe_ep_size", "moe_ep_group"),
)

_UNREADABLE = object()


# 【干什么】检查各种编号和大小有没有互相矛盾，有就报错。
# 为什么重要：编号错了，多卡通信时会互相等待，程序卡住而且没有任何报错。
# 一共检查五类，把所有问题收集起来一起报告。
def _validate_parallel(parallel, source: str) -> None:
    """Check rank bounds, topology factorizations, and group widths.

    Skip unavailable or non-integer values so partially initialized contexts
    can be validated.
    """

    # 小工具：读一个整数，读不到就返回特殊标记。
    def read(name):
        """Return an integer topology value, or ``_UNREADABLE``; exclude booleans."""
        try:
            # 读取。
            value = getattr(parallel, name)
        # 还没有设置过。
        except Exception:
            # 返回"读不到"。
            return _UNREADABLE
        # 不是整数。Python 里 True 也算整数，所以要单独排除。
        if isinstance(value, bool) or not isinstance(value, int):
            # 也当作读不到。
            return _UNREADABLE
        # 返回读到的值。
        return value

    # 存放发现的问题。
    problems = []

    # 检查 1：编号必须在 0 到 大小-1 之间。
    for rank_name, size_name in _RANK_AND_WIDTH:
        # 读编号和大小。
        rank, size = read(rank_name), read(size_name)
        # 有一个读不到。
        if _UNREADABLE in (rank, size):
            # 跳过这一项。
            continue
        # 超出范围。
        if not 0 <= rank < size:
            # 记下问题。
            problems.append(
                f"0 <= {rank_name} < {size_name}\n  {rank} is not a rank of {size}"
            )

    # 检查 2：TP 总卡数 = 注意力 TP × DP × CP。
    terms = ("tp_size", "attn_tp_size", "attn_dp_size", "attn_cp_size")
    # 逐个读取。
    tp_size, a_tp, a_dp, a_cp = (read(n) for n in terms)
    # 都读到了。
    if _UNREADABLE not in (tp_size, a_tp, a_dp, a_cp):
        # 对不上。
        if tp_size != a_tp * a_dp * a_cp:
            # 记下问题。
            problems.append(
                "tp_size == attn_tp_size * attn_dp_size * attn_cp_size\n"
                f"  {tp_size} != {a_tp} * {a_dp} * {a_cp} (= {a_tp * a_dp * a_cp})"
            )

    # 检查 3：TP 总卡数 = MoE 的 EP × DP × TP。
    moe_terms = ("tp_size", "moe_ep_size", "moe_dp_size", "moe_tp_size")
    # 逐个读取。
    tp_size, m_ep, m_dp, m_tp = (read(n) for n in moe_terms)
    # 都读到了。
    if _UNREADABLE not in (tp_size, m_ep, m_dp, m_tp):
        # 对不上。
        if tp_size != m_ep * m_dp * m_tp:
            # 记下问题。
            problems.append(
                "tp_size == moe_ep_size * moe_dp_size * moe_tp_size\n"
                f"  {tp_size} != {m_ep} * {m_dp} * {m_tp} (= {m_ep * m_dp * m_tp})"
            )

    # 检查 4：由三个小编号应该能算回 TP 编号。
    layout_terms = (
        "tp_rank",
        "attn_dp_rank",
        "attn_cp_rank",
        "attn_tp_rank",
        "attn_cp_size",
        "attn_tp_size",
    )
    # 逐个读取。
    tp_rank, r_dp, r_cp, r_tp, w_cp, w_tp = (read(n) for n in layout_terms)
    # 都读到了。
    if _UNREADABLE not in (tp_rank, r_dp, r_cp, r_tp, w_cp, w_tp):
        # 按 DP → CP → TP 的顺序拼回去。
        laid_out = (r_dp * w_cp + r_cp) * w_tp + r_tp
        # 对不上。
        if tp_rank != laid_out:
            # 记下问题。
            problems.append(
                "tp_rank == (attn_dp_rank * attn_cp_size + attn_cp_rank)"
                " * attn_tp_size + attn_tp_rank\n"
                f"  {tp_rank} != ({r_dp} * {w_cp} + {r_cp})"
                f" * {w_tp} + {r_tp} (= {laid_out})"
            )

    # 检查 5：已经建好的通信组，大小要和配置一致。
    for size_name, group_name in _WIDTH_AND_GROUP:
        # 配置的大小。
        size = read(size_name)
        # 读不到。
        if size is _UNREADABLE:
            # 跳过。
            continue
        try:
            # 取出通信组。
            group = getattr(parallel, group_name)
        # 通信组还没有建立。
        except Exception:
            # 跳过。
            continue
        # 通信组实际有几张卡。
        built = getattr(group, "world_size", _UNREADABLE)
        # 和配置不一样。
        if isinstance(built, int) and not isinstance(built, bool) and built != size:
            # 记下问题。
            problems.append(
                f"{group_name}.world_size == {size_name}\n"
                f"  built {built}, configured {size}"
            )

    # 有问题。
    if problems:
        # 一次全部报告，并说明是哪里设置的。
        raise ValueError(
            f"parallel topology is inconsistent (set by {source}):\n"
            + "\n".join(problems)
        )


# 【一句话】存放所有"并行"信息：各种大小、本进程的编号、通信组。
# 【谁创建，活多久】每个进程一份，随进程存在。用 get_parallel() 取得。
# [状态] 同一个字段可能在三个地方有值，从上往下找，先找到的算数：
#     _overrides  临时修改（with 语句内有效）
#     _stamp      永久修改（编号、通信组写在这里）
#     _config     用户配置
class ParallelContext:
    """Parallel configuration, process ranks, and group handles.

    Configured and derived widths come from the published configuration.
    ``publish`` records ranks from the launcher; distributed initialization
    records group handles. Scoped overrides take precedence over permanent
    overrides and configuration. Uninitialized runtime fields raise on read.
    """

    # __slots__：只允许有这三个字段，写错名字会报错。
    __slots__ = ("_overrides", "_stamp", "_config")

    # 创建时都是空的。
    def __init__(self):
        # 临时修改。
        self._overrides = {}  # scoped, restored when the `with` block exits
        # 永久修改。
        self._stamp = {}  # permanent for the process, dropped by clear_stamp
        # 用户配置，publish 时才会填上。
        self._config = None  # parallel config bag, wired at publish

    # 【干什么】读取不存在的属性时，Python 会自动调用它。
    def __getattr__(self, name):
        # 下划线开头的是内部字段。
        if name.startswith("_"):
            # 真的不存在就报错。不这样写会无限递归。
            # This also breaks the recursion when the ``_config`` slot itself is
            # still unset (pickle/copy protocols probe attributes before
            # __init__ runs).
            raise AttributeError(name)
        # 其余的按三层顺序查找。
        return self._read(name)

    # 【干什么】按"临时 → 永久 → 配置"的顺序查找一个字段。
    def _read(self, name):
        """Read a scoped override, permanent override, or published value, in order."""
        # 第一层：临时修改。
        overrides = self._overrides
        # 找到了。
        if name in overrides:
            # 返回。
            return overrides[name]
        # 第二层：永久修改。
        stamp = self._stamp
        # 找到了。
        if name in stamp:
            # 返回。
            return stamp[name]
        # 第三层：用户配置。
        config = self._config
        # 已经发布，并且有这个字段。
        if config is not None and name in config._fields:
            # 返回。
            return getattr(config, name)
        # 还没有发布，但名字是对的。
        if config is None and name in _parallel_config_leaves():
            # 提示"还没有发布"。
            raise ValueError("config namespace 'parallel' not published")
        # 都没找到。看看是不是声明过的推算字段。
        declared = _derived_widths().get(name)
        # 是编号或通信组，还没有写入。
        if declared is not None and not declared.fn:
            # 报错，并说明该怎么设置。
            raise RuntimeError(
                f"parallel name {name!r} has not been written in this process. "
                + declared.doc
                + f" Write it by publishing a rank bundle or building the groups, "
                f"or state it with get_parallel().override({name}=...)"
            )
        # 是推算出来的大小，还没有算。
        if declared is not None:
            # 报错，并说明该怎么设置。
            raise RuntimeError(
                f"derived parallel width {name!r} is not available: it is computed "
                "from the configured leaves at publish, and permanently corrected "
                "when the process groups are built. Nothing is published and "
                "nothing has been set with override_permanently -- publish a "
                f"parallel config, or state the width with get_parallel().override({name}=...)"
            )
        # 名字根本不存在。
        raise AttributeError(f"ParallelContext has no {name!r}")

    # 【干什么】永久修改并行字段，例如写入编号和通信组。
    def override_permanently(self, **values) -> None:
        """Set parallel values until ``clear_stamp`` or ``reset_context``.

        Works without published configuration. Validate the combined topology
        and restore the previous values if validation fails.
        """
        # 找出写错的名字。
        unknown = set(values) - _parallel_fields()
        # 有写错的。
        if unknown:
            # 报错。
            raise ValueError(f"unknown parallel field(s): {sorted(unknown)}")
        # 备份。
        saved = dict(self._stamp)
        # 先写进去。
        self._stamp.update(values)
        try:
            # 再检查有没有矛盾。
            _validate_parallel(self, "override_permanently")
        # 有矛盾。
        except Exception:
            # 恢复备份。
            self._stamp = saved
            # 继续抛出异常。
            raise

    # 【干什么】清除所有永久修改。
    def clear_stamp(self) -> None:
        """Drop every stamped name, ranks included."""
        # 清空。
        self._stamp.clear()

    # 【干什么】临时修改，离开 with 时自动恢复。
    # [例] with get_parallel().override(tp_size=1): ...
    @contextmanager
    def override(self, **kwargs):
        """Temporarily force parallel values, restoring on exit. Validates keys and
        supports nesting."""
        # 找出写错的名字。
        unknown = set(kwargs) - _parallel_fields()
        # 有写错的。
        if unknown:
            # 报错。
            raise ValueError(f"unknown parallel field(s): {sorted(unknown)}")
        # 备份。
        saved = dict(self._overrides)
        # 写进去。
        self._overrides.update(kwargs)
        try:
            # 检查有没有矛盾。
            _validate_parallel(self, "override")
        # 有矛盾。
        except Exception:
            # 恢复备份。
            self._overrides = saved
            # 继续抛出异常。
            raise
        try:
            # yield 之前是进入 with 时做的，之后是离开时做的。
            yield self
        # 不管 with 里有没有出错。
        finally:
            # 都恢复原样。
            self._overrides = saved


# 【干什么】列出所有声明为"推算得来"的并行字段。
def _derived_widths() -> dict:
    """Return parallel ``Derived`` declarations, including ranks and groups."""
    from sglang.srt.arg_groups.arg_utils import Derived
    from sglang.srt.arg_groups.fields.parallel import Parallel

    # 名字 → 声明。
    return {
        name: decl for name, decl in vars(Parallel).items() if isinstance(decl, Derived)
    }


# 【干什么】给每个推算字段生成一个属性，这样编辑器能提示、能看到说明。
def _install_parallel_properties() -> None:
    """Expose declared parallel fields as documented properties.

    Properties support class-level introspection; all reads use ``_read``.
    """
    # 逐个字段处理。
    for name, decl in _derived_widths().items():

        # 读取函数。_name=name 是为了记住这一轮循环的值，否则所有函数都会用最后一个。
        def getter(self, _name=name):
            # 按三层顺序查找。
            return self._read(_name)

        # 函数名改成字段名。
        getter.__name__ = name
        # 附上说明。
        getter.__doc__ = decl.doc
        # 装到类上。
        setattr(ParallelContext, name, property(getter))


_install_parallel_properties()


# [略过] 【干什么】线性注意力按哪个组来切分。
def linear_attn_parallel_group() -> str:
    """The group linear attention partitions its heads over: the attention-TP
    group, or the TP group under CP-TP group sharing, where the attention-TP
    group is one rank wide."""
    # 特殊模式用整个 TP 组，否则用注意力 TP 组。
    return "tp" if get_parallel().enable_cp_tp_group_sharing else "attn_tp"


# [略过] 【干什么】上面那个组有几张卡。
def linear_attn_tp_size() -> int:
    """The width of ``linear_attn_parallel_group()``."""
    # 拼出字段名再读取。
    return getattr(get_parallel(), f"{linear_attn_parallel_group()}_size")


# [略过] 【干什么】本卡在上面那个组里的编号。
def linear_attn_tp_rank() -> int:
    """This rank's index in ``linear_attn_parallel_group()``."""
    # 拼出字段名再读取。
    return getattr(get_parallel(), f"{linear_attn_parallel_group()}_rank")


# [略过] 【干什么】投机解码的草稿模型按哪个组来切分。
def draft_attn_parallel_group() -> str:
    """The group an attention-owning draft uses, resolved in the target scope.

    With CP and no attention DP, the draft runs on full TP without CP.
    Otherwise it stays within attention TP, preserving independent DP drafts.
    """
    # 取出并行信息。
    parallel = get_parallel()
    # 开了 CP 而没开 DP 时用整个 TP 组，否则用注意力 TP 组。
    return (
        "tp" if parallel.attn_cp_size > 1 and parallel.attn_dp_size == 1 else "attn_tp"
    )


# [略过] 【干什么】上面那个组有几张卡。
def draft_attn_tp_size() -> int:
    """The width of ``draft_attn_parallel_group()`` in the target scope."""
    # 拼出字段名再读取。
    return getattr(get_parallel(), f"{draft_attn_parallel_group()}_size")


# 【干什么】判断本进程是不是带头的 rank：由它负责和其他进程收发消息。
def is_scheduler_io_rank() -> bool:
    """Whether this scheduler rank receives requests from the tokenizer and
    sends outputs to the detokenizer: pipeline, attention-TP and attention-CP
    rank 0, one per attention-DP group."""
    # 读取本进程的并行位置。
    parallel = get_parallel()
    # 三个条件必须同时满足：
    return (
        # 第一段流水线，
        parallel.pp_rank == 0
        # 组内张量并行编号为 0，
        and parallel.attn_tp_rank == 0
        # 组内上下文并行编号为 0。
        # [例] tp_size=4，不开 DP → 只有 rank 0 是 True；
        #      tp_size=4, dp_size=2 → rank 0 和 rank 2 都是 True
        and parallel.attn_cp_rank == 0
    )


# 【一句话】下面各种"开关组"的共同基类：写错名字会报错，还支持临时修改。
# 和配置的区别：配置是用户给的，开关是程序运行时自己记录的状态。
class _FlagGroupBase(msgspec.Struct):
    """Shared flag-group behavior: typo-safe writes + transactional ``override()``.

    ``__struct_fields__`` is the single source of truth for which leaves exist,
    so a mistyped name fails loudly instead of creating a stray attribute. The
    write goes through ``super().__setattr__``: a ``Struct`` keeps its fields in
    its own layout, so ``object.__setattr__`` does not reach them.
    """

    # 【干什么】给字段赋值时自动调用。
    def __setattr__(self, name: str, value: Any) -> None:
        # 没有这个字段。
        if name not in type(self).__struct_fields__:
            # 报错，防止因为拼错而悄悄新建一个字段。
            raise AttributeError(
                f"{type(self).__name__} has no flag '{name}' (leaves are "
                "declared as struct fields; check for typos)"
            )
        # 正常赋值。
        super().__setattr__(name, value)

    # 【干什么】临时修改开关，离开 with 时恢复。主要给测试用。
    @contextmanager
    def override(self, **kwargs):
        """Temporarily force flag values, restoring on exit. Transactional
        (keys validated before any write) — the test-only injection
        primitive."""
        # 所有合法的名字。
        fields = type(self).__struct_fields__
        # 找出写错的。
        unknown = set(kwargs) - set(fields)
        # 有写错的。
        if unknown:
            # 报错。
            raise ValueError(
                f"unknown flag(s) for {type(self).__name__}: {sorted(unknown)}"
            )
        # 备份原来的值。
        saved = {name: getattr(self, name) for name in kwargs}
        # 逐个修改。
        for name, value in kwargs.items():
            # 写入新值。
            setattr(self, name, value)
        try:
            # 执行 with 里的代码。
            yield self
        # 不管有没有出错。
        finally:
            # 逐个恢复。
            for name, value in saved.items():
                # 写回原值。
                setattr(self, name, value)


# 录制 CUDA graph 时用的开关。
class CaptureFlags(_FlagGroupBase):
    """Capture-time flags; never frozen (written during cuda-graph capture)."""

    # 是否使用 torch.compile。
    # Seeded from server_args at publish; a model whose _can_torch_compile is
    # False clears it during warmup (the only post-publish writer).
    enable_torch_compile: bool = False

    # [略过] 录制期间，不提前释放张量。
    # Set for the duration of decode/spec graph capture (model_capture_mode).
    # While set, dispose_tensor() is a no-op so deep_gemm's pre-permute does not
    # free hidden_states that the dual-stream MoE shared expert reads afterward.
    disable_dispose_tensor: bool = False


# [略过] MoE（混合专家模型）用的开关。第一遍不用看，用到时再查。
class MoeFlags(_FlagGroupBase):
    """MoE runtime flags, materialized by ``initialize_moe_config`` (scheduler
    init, after distributed setup). ``a2a_backend`` / ``runner_backend`` /
    ``disable_fp4_allgather`` are the ACTIVE values: the speculative contexts
    in ``layers.moe.utils`` swap them around draft-model forwards. Values are
    the parsed enums from ``layers.moe.utils``; ``None`` means "not
    initialized yet" and the accessors fall back lazily.
    """

    # [略过] 专家之间用什么方式通信。
    a2a_backend: Any = None
    # [略过] 用哪种算子实现。
    runner_backend: Any = None
    # [略过] 草稿模型用的算子实现。
    speculative_runner_backend: Any = None
    # [略过] 草稿模型用的通信方式。
    speculative_a2a_backend: Any = None
    # [略过] DeepEP（一种专家通信库）的模式。
    deepep_mode: Any = None
    # [略过] DeepEP 的配置。
    deepep_config: str | None = None
    # [略过] 华为昇腾显卡的 MoE 配置。
    moe_ascend_ops_config: Any = None
    # [略过] 是否把一批拆成两半交替执行（TBO）。
    tbo_enabled: bool | None = None
    # [略过] 是否在单批内部让计算和通信重叠（SBO）。
    sbo_enabled: bool | None = None
    # [略过] 两半的 token 数相差多少以内才拆。
    tbo_token_distribution_threshold: float | None = None
    # [略过] 是否禁用 FP4 的一种通信方式。
    disable_fp4_allgather: bool | None = None
    # [略过] 量化方式。
    quantization: str | None = None
    # [略过] 当前是否正在处理草稿模型。
    # True while draft construction/backend scopes are active.
    in_speculative_scope: bool = False
    # [略过] 草稿模型是否使用单独的通信空间。
    # Draft construction/execution uses a separate one-sided A2A workspace from
    # the target model's concurrently live CUDA graphs.
    speculative_context: bool = False


# [略过] 注意力 DP 用的开关。
class DpFlags(_FlagGroupBase):
    """DP-attention runtime flags set by ``initialize_dp_attention``.

    Attention-DP width and rank are stored on ``get_parallel()``.
    """

    # 是否开启。
    enabled: bool = False
    # 是否用全局通信组来收集数据。
    use_world_group_for_gather: bool = False
    # 新加入的卡是否跳过一次收集。
    joiner_skip_all_gather: bool = False
    # 是否给空闲的卡补上假数据，让大家步调一致。
    # Hybrid-SSM models materialize idle ranks via the MAX_LEN fabricated-row
    # conversion (set when hf_config has hybrid_override_pattern).
    max_len_with_idle: bool = False
    # 是否正在录制 prefill 的 CUDA graph。
    # Set while the prefill CUDA graph runner captures; latched by the DP
    # gather/scatter helpers, whose captured geometry needs one shared bucket.
    capturing_prefill_graph: bool = False
    # 录好的 graph 里有没有 DP 通信。
    prefill_graph_has_dp_gather: bool = False
    # 录好的 graph 里有没有"等所有卡到齐"的步骤。
    # Set during prefill-graph capture by breaks that capture graphs of their own
    # behind TP-group barriers; every DP rank must then take the same path.
    prefill_graph_has_rank_barrier: bool = False
    # 草稿模型运行时，本进程在同步中的位置。
    # This process's slot in the target's DP sync while a draft scope narrows
    # attention; dp_gather_width() also reads it as the in-scope marker.
    scoped_gather_slot: Optional[int] = None
    # 收集数据用的缓冲区：每个 token 的向量维度。
    # DP gathered-buffer allocation metadata (model hidden size / dtype /
    # device), set by initialize_dp_attention alongside the flags above.
    buffer_hidden_size: Any = None
    # 缓冲区的数据类型。
    buffer_dtype: Any = None
    # 缓冲区在哪个设备上。
    buffer_device: Any = None


# [略过] LayerNorm 序列并行用的开关。
class SpFlags(_FlagGroupBase):
    """LayerNorm sequence-parallelism flags, materialized by
    ``initialize_layernorm_sp`` (after distributed setup; reads the model
    config). See ``layers.layernorm_sp``."""

    # 是否开启。
    enabled: bool = False


# 【一句话】把上面几组开关放在一起，用 get_flags() 取得。
class Flags(_FlagGroupBase):
    """Mutable runtime state; resolved configuration lives in the config bags."""

    # 录制相关。default_factory：每次创建对象时新建一份，不共用。
    capture: CaptureFlags = msgspec.field(default_factory=CaptureFlags)
    # MoE 相关。
    moe: MoeFlags = msgspec.field(default_factory=MoeFlags)
    # 注意力 DP 相关。
    dp: DpFlags = msgspec.field(default_factory=DpFlags)
    # 序列并行相关。
    sp: SpFlags = msgspec.field(default_factory=SpFlags)


# 【一句话】整个进程只需要一份的资源，都登记在这里。用 get_resources() 取得。
class Resources(_FlagGroupBase):
    """Process-level resource handles: named slots with one reset lifecycle,
    scoped test injection via ``override()``, and the creation/publish
    semantics kept in the owning modules' accessors (which are thin shims
    over these slots)."""

    # CUDA graph 共用的显存池。prefill 和 decode 的 graph 不会同时执行，可以共用。
    # CUDA graph memory pool shared across the prefill and decode graph
    # backends (created lazily by model_executor.runner_utils.pool).
    graph_memory_pool: Any = None
    # [略过] 显存池借给别人用的状态。
    graph_pool_borrow: GraphPoolBorrowState | None = None
    # [略过] 记录 MoE 专家使用情况的对象。
    # EPLB: per-process recorder and the publish-once location metadata
    # (owning accessors live in sglang.srt.eplb).
    expert_distribution_recorder: Any = None
    # [略过] 每个专家放在哪张卡上。
    expert_location_metadata: Any = None
    # [略过] 每一层的负载均衡计算器。
    # LPLB: layer_id -> solver.
    lplb_solvers: dict = msgspec.field(default_factory=dict)
    # 按名字保存的 GPU stream（命令队列）。
    # Named side streams (see RuntimeContext.get_stream): name -> stream.
    streams: dict = msgspec.field(default_factory=dict)
    # 按名字保存的长期使用的张量。
    # Named persistent buffers (see RuntimeContext.get_buffer): name -> tensor.
    # Accessors with bespoke semantics (grow-only, per-device keys) manage
    # their entries directly.
    buffers: dict = msgspec.field(default_factory=dict)
    # [略过] 重复使用的 CUDA 事件。
    # Persistent reusable CUDA events for non-EP DP TBO, keyed by
    # (kind, subbatch) — see dp_attention._tbo_event for why reuse matters.
    tbo_event_pool: dict = msgspec.field(default_factory=dict)
    # [略过] 记录稀疏注意力选中位置的对象。
    # State capturers (installed by their subsystems when capture is on).
    indexer_capturer: Any = None
    # [略过] 记录 MoE 专家选择的对象。
    experts_capturer: Any = None
    # 多卡启动时互相交换信息用的小型存储。
    # The shared TCPStore created during distributed initialization.
    tcp_store: Any = None
    # 调用链追踪的详细程度。
    # Trace verbosity; the accessor seeds it lazily from SGLANG_TRACE_LEVEL.
    trace_level: Any = None


# [略过] LoRA 计算时，token 是按哪种方式分布的。
class LoRABatchLayout(Enum):
    """Token layout used by LoRA kernels in the current model section."""

    # [略过] 只有本 DP 组的 token。
    DP_LOCAL = auto()
    # [略过] 整个 TP 组的 token。
    TP_GLOBAL = auto()


# 【一句话】只在一次前向里有效的开关，用 get_forward() 取得。
# [并发] 用两种方式存放：
#     _vars   每个线程、协程各有一份，互不影响
#     _plain  普通字典。编译后的代码读不了上面那种，只能用这种
# 怎么读：第一遍知道"每次前向的临时开关放在这里"就够了。
class ForwardFlags:
    """Scoped per-forward flags.

    Eager-only flags use ContextVars for thread and nested-scope isolation.
    ``_GRAPH_VISIBLE`` flags use plain dict slots because Dynamo cannot trace
    ContextVar access. Their readers and writers run on one thread per process.
    ``scoped`` restores both backings on exit; ``set`` supports unscoped setters.
    """

    # 所有开关和默认值。没有写在这里的名字都不合法。
    _DEFAULTS = {
        "multi_stream": False,
        "moe_output_buffer": None,
        # Attention-TP input-scattering (set per forward by
        # AttnTpContext.maybe_input_scattered / set_attn_inputs).
        "attn_input_scattered": False,
        "attn_inputs": None,
        # Sticky across forwards: every ForwardBatch construction writes it;
        # graph runners force False around capture.
        "is_extend_in_batch": False,
        # Per-layer MLP collective control (set by decoder via scoped()
        # around the MLP / MoE / hybrid mixer call).
        # mlp_reduce_scatter: postprocess will reduce-scatter (skip MLP AR).
        # flashinfer_trtllm_bypass: deepseek dual-stream graph topk bypass.
        # defer_moe_finalize: next layer's fused collective absorbs the finalize.
        "mlp_reduce_scatter": False,
        "flashinfer_trtllm_bypass": False,
        "defer_moe_finalize": False,
        # Attention runs on a DP-local token batch. The MLP runs after the DP
        # gather and therefore uses the TP-global token batch.
        "lora_batch_layout": LoRABatchLayout.DP_LOCAL,
        # LayerNorm sequence parallelism region; see layers/layernorm_sp.py.
        "sp_active": False,
        # This forward's MoE runs on attention-TP-local token slices (the
        # ForwardBatch.attn_tp_sequence_sharded decision, stamped by the model
        # that slices); read by the benchmark routing override.
        "attn_tp_sequence_sharded": False,
        # Physical token rows in TP rank order for the current Ascend MoE call.
        "ascend_allgather_row_sizes": None,
    }

    # 这些开关会在编译后的代码里读写，所以要放进普通字典。
    # Read/written inside compiled graphs (vocab embedding, layer boundaries,
    # EP dispatch, DP gather/scatter, MLP/MoE skip-AR): plain-slot backed.
    # Before moving a flag out of this set, prove no read/write site sits
    # under torch.compile.
    _GRAPH_VISIBLE = frozenset(
        {
            "attn_input_scattered",
            "attn_inputs",
            "is_extend_in_batch",
            "mlp_reduce_scatter",
            "flashinfer_trtllm_bypass",
            "defer_moe_finalize",
            "lora_batch_layout",
            "sp_active",
            "attn_tp_sequence_sharded",
        }
    )

    # 只允许有这两个字段。
    __slots__ = ("_vars", "_plain")

    # 按默认值创建。
    def __init__(self):
        import contextvars

        # 用 object.__setattr__ 是因为本类禁止直接赋值（见下面的 __setattr__）。
        object.__setattr__(
            self,
            "_plain",
            {
                name: default
                for name, default in self._DEFAULTS.items()
                if name in self._GRAPH_VISIBLE
            },
        )
        # 其余的开关用 ContextVar 存放。
        object.__setattr__(
            self,
            "_vars",
            {
                name: contextvars.ContextVar(f"forward.{name}", default=default)
                for name, default in self._DEFAULTS.items()
                if name not in self._GRAPH_VISIBLE
            },
        )

    # 【干什么】读取开关。
    def __getattr__(self, name: str) -> Any:
        # 普通字典。
        plain = self._plain
        # 在里面。
        if name in plain:
            # 返回。
            return plain[name]
        try:
            # 从 ContextVar 里读。
            return self._vars[name].get()
        # 两边都没有。
        except KeyError:
            # 报错。
            raise AttributeError(
                f"ForwardFlags has no flag '{name}' (flags are declared in "
                "ForwardFlags._DEFAULTS; check for typos)"
            ) from None

    # 【干什么】禁止直接赋值。
    def __setattr__(self, name: str, value: Any) -> None:
        # 报错，提示用 scoped()。这样不会忘记恢复。
        raise AttributeError(
            "ForwardFlags is written through scoped(**kw) (or the legacy "
            "set() shim), never by attribute assignment"
        )

    # 【干什么】直接设置，不会自动恢复。为了兼容旧代码而保留。
    def set(self, name: str, value: Any) -> None:
        """Unscoped write for legacy setter shims; persists until the next
        write (current context only, for contextvar-backed flags)."""
        # 在普通字典里。
        if name in self._plain:
            # 写入。
            self._plain[name] = value
        # 否则。
        else:
            # 写到 ContextVar。
            self._vars[name].set(value)

    # 【干什么】临时设置，离开 with 时恢复。
    # [例] with get_forward().scoped(multi_stream=True): ...
    @contextmanager
    def scoped(self, **kwargs):
        """Set flags for the current scope, restoring on exit. Transactional
        (keys validated before any write) and exception-safe."""
        # 找出写错的名字。
        unknown = set(kwargs) - set(self._DEFAULTS)
        # 有写错的。
        if unknown:
            # 报错。
            raise ValueError(f"unknown forward flag(s): {sorted(unknown)}")
        # 备份普通字典里的值。
        plain_saved = [
            (name, self._plain[name]) for name in kwargs if name in self._plain
        ]
        # ContextVar 的恢复凭证。
        tokens = []
        # 逐个设置。
        for name, value in kwargs.items():
            # 在普通字典里。
            if name in self._plain:
                # 写入。
                self._plain[name] = value
            # 否则。
            else:
                # 写到 ContextVar，并保存凭证。
                tokens.append((self._vars[name], self._vars[name].set(value)))
        try:
            # 执行 with 里的代码。
            yield self
        # 不管有没有出错。
        finally:
            # 倒序恢复：同一个开关被改过多次时，这样才能回到最初的值。
            for var, token in reversed(tokens):
                # 用凭证恢复。
                var.reset(token)
            # 普通字典同样倒序恢复。
            for name, value in reversed(plain_saved):
                # 写回原值。
                self._plain[name] = value


# 【一句话】一组配置，例如 get_schedule() 返回的就是它。
# 【谁创建，活多久】publish 时由 _build_config_bags 创建，随进程存在。
# [图] get_exec() ── exec（_ConfigBag）
#                    ├─ moe   （子组，也是 _ConfigBag）
#                    ├─ graph （子组）
#                    └─ ...
# 只读：直接赋值会报错，必须用 override，这样每次改动都有记录。
class _ConfigBag:
    """Resolved namespace with nested bags and guarded writes.

    Publication snapshots resolved values; ``RuntimeContext.override`` updates
    them permanently and ``override`` restores scoped changes on exit.
    Leaves and sub-bags are real instance attributes so Dynamo can trace reads.
    ``_fields`` and ``_subs`` track names for routing and restoration.
    """

    # 创建时传入路径，例如 "exec.moe"。
    def __init__(self, path: str):
        # 保存路径，报错时用。
        object.__setattr__(self, "_path", path)
        # 本组的字段。
        object.__setattr__(self, "_fields", {})  # {leaf: value}
        # 本组的子组。
        object.__setattr__(self, "_subs", {})  # {subname: _ConfigBag}

    # 【干什么】正常途径找不到属性时才会调用它。
    def __getattr__(self, name: str) -> Any:
        # 先看字段。
        # Fallback only: real leaves/sub-bags resolve via __dict__ before this
        # runs. Uses object.__getattribute__ (not self._fields) to stay safe if
        # invoked before __init__ populates the bookkeeping dicts.
        fields = object.__getattribute__(self, "_fields")
        # 找到了。
        if name in fields:
            # 返回。
            return fields[name]
        # 再看子组。
        subs = object.__getattribute__(self, "_subs")
        # 找到了。
        if name in subs:
            # 返回。
            return subs[name]
        # 取出路径。
        path = object.__getattribute__(self, "_path")
        # 都没有，报错。
        raise AttributeError(f"config namespace {path!r} has no leaf/subgroup {name!r}")

    # 【干什么】禁止直接赋值。
    def __setattr__(self, name: str, value: Any) -> None:
        # 报错，并告诉开发者正确的写法。
        raise AttributeError(
            f"config namespace {self._path!r} is read-only; write via "
            "get_context().override(source, ...) or the scoped .override(**kw)"
        )

    # 【干什么】内部使用：真正写入一个字段。
    def _set(self, name: str, value: Any) -> None:
        """Update the leaf map and traceable attribute, bypassing the write guard."""
        # 写到字典里。
        object.__getattribute__(self, "_fields")[name] = value
        # 同时写成真正的属性，这样读取快，编译时也能识别。
        object.__setattr__(self, name, value)

    # 【干什么】内部使用：登记一个子组。
    def _set_sub(self, name: str, sub: _ConfigBag) -> None:
        """Register a nested bag in the lookup map and as a traceable attribute."""
        # 写到字典里。
        object.__getattribute__(self, "_subs")[name] = sub
        # 同时写成真正的属性。
        object.__setattr__(self, name, sub)

    # 【干什么】支持 "字段名" in 配置组 的写法。
    def __contains__(self, name: str) -> bool:
        # 看字典里有没有。
        return name in object.__getattribute__(self, "_fields")

    # 【干什么】临时修改，离开 with 时恢复。
    @contextmanager
    def override(self, **kwargs):
        """Temporarily override this bag's leaves, validating all keys before writing.

        Restores on exit; use ``RuntimeContext.override`` for permanent changes.
        """
        # 所有字段。
        fields = object.__getattribute__(self, "_fields")
        # 找出写错的名字。
        unknown = set(kwargs) - set(fields)
        # 有写错的。
        if unknown:
            # 取出路径。
            path = object.__getattribute__(self, "_path")
            # 报错。
            raise ValueError(f"unknown config leaf for {path!r}: {sorted(unknown)}")
        # 备份原来的值。
        saved = {name: fields[name] for name in kwargs}
        # 逐个修改。
        for name, value in kwargs.items():
            # 写入。
            self._set(name, value)
        try:
            # 执行 with 里的代码。
            yield self
        # 不管有没有出错。
        finally:
            # 逐个恢复。
            for name, value in saved.items():
                # 写回原值。
                self._set(name, value)


# 【干什么】把一大堆启动参数，按类别整理成一组组配置。
# [例] ServerArgs 里的 chunked_prefill_size 属于 "schedule"
#      → 放进 schedule 组 → 以后用 get_schedule().chunked_prefill_size 读取
# [图] ServerArgs（几百个字段平铺）──▶ {"schedule": 组, "memory": 组, ...}
def _build_config_bags(server_args: Any) -> dict:
    """Project resolved fields by namespace, rejecting leaf/subgroup name collisions."""
    from sglang.srt.arg_groups.arg_utils import namespace_of
    from sglang.srt.arg_groups.overrides import resolution_result

    # 特殊标记，用来区分"没有这个字段"和"值是 None"。
    _MISSING = object()
    # 存放所有的顶层组。
    tops: dict = {}
    # 逐个字段处理。path 是它属于哪一组，例如 "exec.moe"。
    for field, path in namespace_of(type(server_args)).items():
        # 取最终生效的值（补过默认值之后的）。
        value = resolution_result(server_args, field, _MISSING)
        # 没有取到。
        if value is _MISSING:
            # 报错。
            raise AttributeError(
                f"config field {field!r} belongs to namespace {path!r} but is absent from "
                f"the published {type(server_args).__name__}; cannot project its bag leaf"
            )
        # 拆开路径。[例] "exec.moe" → ["exec", "moe"]
        parts = path.split(".")
        # 找到顶层组。
        bag = tops.get(parts[0])
        # 还没有。
        if bag is None:
            # 新建一个。
            bag = tops[parts[0]] = _ConfigBag(parts[0])
        # 再一级一级往下找。
        for depth in range(1, len(parts)):
            # 这一级的名字。
            name = parts[depth]
            # 已经有同名的字段。
            if name in object.__getattribute__(bag, "_fields"):
                # 报错：不能既是字段又是子组。
                raise ValueError(
                    f"config namespace collision: {'.'.join(parts[: depth + 1])!r} "
                    "is declared as both a leaf and a subgroup"
                )
            # 现有的子组。
            subs = object.__getattribute__(bag, "_subs")
            # 找这一级。
            child = subs.get(name)
            # 还没有。
            if child is None:
                # 新建一个。
                child = _ConfigBag(".".join(parts[: depth + 1]))
                # 登记到上一级。
                bag._set_sub(name, child)
            # 进入这一级，继续往下。
            bag = child
        # 反过来检查：已经有同名的子组。
        if field in object.__getattribute__(bag, "_subs"):
            # 报错。
            raise ValueError(
                f"config namespace collision: leaf {field!r} under {path!r} "
                "clashes with a subgroup of the same name"
            )
        # 写入字段。
        bag._set(field, value)
    # 再加上推算出来的字段。
    _install_derived_leaves(tops, server_args)
    # 返回所有的组。
    return tops


# 【干什么】计算"推算得来"的字段，并放进对应的组。例如 attn_tp_size。
def _install_derived_leaves(tops: dict, server_args: Any) -> None:
    """Compute declared derived leaves once at publication.

    Derivations receive the whole resolved config because they may span namespaces.
    """
    import importlib

    from sglang.srt.arg_groups.arg_utils import _NO_DEFAULT, Derived
    from sglang.srt.arg_groups.model_override_base import resolved_view

    # 参数类里登记的所有类别。
    namespaces = getattr(type(server_args), "_NAMESPACES", None)
    # 没有登记（例如测试用的假对象）。
    if not namespaces:
        # 不用做。
        return
    # 完整配置的只读视图，计算时可能用到任何字段。
    view = resolved_view(server_args)
    # 逐个类别处理。
    for source in namespaces:
        # 它的路径。
        path = getattr(source, "_NS_PATH", None)
        # 没有路径。
        if path is None:
            # 跳过。
            continue
        # 逐个看里面的声明。
        for name, decl in vars(source).items():
            # 不是推算字段。
            if not isinstance(decl, Derived):
                # 跳过。
                continue
            # 没有计算公式，要等运行时才写入（例如编号）。
            if not decl.fn:
                # 但有默认值。
                # Initialize runtime-only fields that declare a default.
                if decl.default is not _NO_DEFAULT:
                    # 找到顶层组。
                    bag = tops.get(path.split(".")[0])
                    # 逐级往下找。
                    for segment in path.split(".")[1:]:
                        # 上一级不存在时，结果也是 None。
                        bag = bag and getattr(bag, segment, None)
                    # 找到了。
                    if bag is not None:
                        # 写入默认值。
                        bag._set(name, decl.default)
                # 处理下一个。
                continue
            # 公式写成"模块名.函数名"，从最后一个点拆开。
            module, _, attr = decl.fn.rpartition(".")
            # 找到顶层组。
            bag = tops.get(path.split(".")[0])
            # 逐级往下找。
            for segment in path.split(".")[1:]:
                # 上一级不存在时，结果也是 None。
                bag = bag and getattr(bag, segment, None)
            # 没找到。
            if bag is None:
                # 跳过。
                continue
            # 导入模块，取出函数，用完整配置计算，再写入。
            bag._set(name, getattr(importlib.import_module(module), attr)(view))


# 【干什么】读一个参数：优先用最终生效的值，没有就用原始字段。
def _resolved_or_field(server_args: Any, name: str, default: Any) -> Any:
    """What resolution decided for `name`, falling back to the field.

    Publishes that carry no config at all (sentinels, mocks) have neither, and
    answer with `default`.
    """
    # 连参数都没有。
    if server_args is None:
        # 返回默认值。
        return default
    from sglang.srt.arg_groups.overrides import resolution_result

    # 最终生效的值。
    decided = resolution_result(server_args, name)
    # 有。
    if decided is not None:
        # 返回。
        return decided
    # 用原始字段，再没有就用默认值。
    return getattr(server_args, name, default)


# 【一句话】整个进程的运行信息都在这里：配置、并行信息、开关、资源。
# 【谁创建，活多久】每个进程一份，模块导入时创建，随进程存在。
# [图] _CONTEXT
#        ├─ parallel      并行信息        get_parallel()
#        ├─ _config_bags  整理好的配置    get_schedule() 等
#        ├─ flags         运行时开关      get_flags()
#        ├─ resources     共用资源        get_resources()
#        └─ forward       单次前向的开关  get_forward()
# [对照 nano-vllm] nano-vllm 把 config 对象一层层传下去；
#      SGLang 的配置太多，改成了"发布一次，到处可读"。
class RuntimeContext:
    """Container for the structured runtime accessors; exposes ``parallel``,
    ``server_args``, the resolved config namespace bags, ``flags``,
    ``resources``, and ``forward``."""

    # 只允许有这些字段。
    __slots__ = (
        "parallel",
        "_server_args",
        "_config_bags",
        "_overrides_log",
        "_publish_role",
        "flags",
        "resources",
        "forward",
    )

    # 创建时，除了并行信息都是空的。
    def __init__(self, parallel: ParallelContext):
        # 并行信息。
        self.parallel = parallel
        # 用户的原始参数。
        self._server_args: ServerArgs | None = None
        # 整理好的配置，publish 之后才有。
        self._config_bags: dict | None = None
        # publish 之后的修改记录：（谁改的，改了什么）。
        self._overrides_log: list = []
        # 本进程的角色，例如 "scheduler"、"tokenizer"。
        self._publish_role: str | None = None
        # 运行时开关。
        self.flags = Flags()
        # 共用资源。
        self.resources = Resources()
        # 单次前向的开关。
        self.forward = ForwardFlags()

    # 【干什么】按名字取得一个 GPU stream，没有就新建。
    # stream：GPU 的命令队列，不同队列里的命令可以同时执行。
    def get_stream(self, name: str) -> Any:
        """Get or create a named process stream. Call before CUDA graph capture."""
        from sglang.srt.arg_groups.overrides import resolution_result

        # 找现有的。
        stream = self.resources.streams.get(name)
        # 没有。
        if stream is None:
            import torch

            # 用哪种设备，默认 cuda。
            device = (
                resolution_result(self._server_args, "device")
                if self._server_args
                else "cuda"
            )
            # 新建。
            stream = torch.get_device_module(device).Stream()
            # 存起来，下次直接用。
            self.resources.streams[name] = stream
        # 返回。
        return stream

    # 【干什么】直接指定某个名字用哪个 stream，主要给测试用。
    def set_stream(self, name: str, stream: Any) -> Any:
        """Install (or replace) the named stream — explicit injection for
        tests and backends that bring their own stream."""
        # 存起来。
        self.resources.streams[name] = stream
        # 返回。
        return stream

    # 【干什么】按名字取得一个长期使用的张量，没有就用 factory() 新建。
    def get_buffer(self, name: str, factory: Any) -> Any:
        """Get or create a named persistent buffer using ``factory()``."""
        # 找现有的。
        buf = self.resources.buffers.get(name)
        # 没有。
        if buf is None:
            # 新建。
            buf = factory()
            # 存起来。
            self.resources.buffers[name] = buf
        # 返回。
        return buf

    # 【干什么】读取原始启动参数。
    @property
    def server_args(self) -> ServerArgs:
        """The process-wide ``ServerArgs`` (context-owned slot)."""
        # 取出。
        server_args = self._server_args
        # 还没有发布。
        if server_args is None:
            # 报错。
            # Verbatim legacy message: tests and user scripts may match on it.
            raise ValueError("Global server args is not set yet!")
        # 返回。
        return server_args

    # 【干什么】保存启动参数，并重新整理所有配置。publish 的核心步骤。
    # [坑] 会丢掉之前的所有临时修改，所以每个进程只应该发布一次。
    def set_server_args(self, server_args: ServerArgs) -> None:
        """Replace the raw input and rebuild resolved config bags, clearing override provenance."""
        # 是否使用 torch.compile 是一个开关，不是配置，单独设置。
        self.flags.capture.enable_torch_compile = bool(
            _resolved_or_field(server_args, "enable_torch_compile", False)
        )
        # 保存原始参数。
        self._server_args = server_args
        # 需要保留的值。
        # Preserve the launcher-assigned device when rebuilding config bags.
        stated = {}
        # 之前发布过。
        if self._config_bags is not None:
            # 旧的 device 组。
            device = self._config_bags.get("device")
            # 它的字段。
            fields = object.__getattribute__(device, "_fields") if device else {}
            # 已经指定过用哪张 GPU。
            if "gpu_id" in fields:
                # 记下来。它是启动者分配的，不在参数里，重新整理会丢失。
                stated["gpu_id"] = fields["gpu_id"]
        # 重新整理全部配置。
        self._config_bags = _build_config_bags(server_args)
        # 新的 device 组。
        device = self._config_bags.get("device")
        # 有要保留的值。
        if stated and device is not None:
            # 写回去。
            device._set("gpu_id", stated["gpu_id"])
        # 投机解码的配置组。
        spec = self._config_bags.get("spec")
        # 存在。
        if spec is not None:
            from sglang.srt.arg_groups.overrides import (
                max_speculative_num_draft_tokens as max_draft_tokens_of,
            )

            # [略过] 记下启动时草稿 token 的最大数量，按它预留空间。
            # Keep the launch-time capacity stable while adaptive algorithms
            # change the active width in this bag.
            spec._set(
                "max_speculative_num_draft_tokens",
                max_draft_tokens_of(server_args),
            )
        # 让并行信息能读到新配置。
        self.parallel._config = self._config_bags.get("parallel")
        # 清空修改记录。
        # A direct install is roleless; ``publish`` assigns the role afterwards.
        self._overrides_log = []
        # 清空角色，publish 随后会设置。
        self._publish_role = None

    # 【干什么】按名字取一组配置。get_schedule() 等函数最终都会调用它。
    def config_bag(self, name: str) -> _ConfigBag:
        """Return a top-level namespace bag; raise if it has not been published."""
        # 所有的组。
        bags = self._config_bags
        # 还没有发布，或者名字不对。
        if not bags or name not in bags:
            # 报错。看到这个错误，说明在 publish 之前就读了配置。
            raise ValueError(f"config namespace {name!r} not published")
        # [略过] 开了调试模式。
        if _ROLE_NS_MODE != "off":
            # [略过] 检查这个角色该不该读这一组。
            self._check_role_namespace(name)
        # 返回这一组。
        return bags[name]

    # 【干什么】某一组配置是否已经发布。
    def is_config_namespace_published(self, name: str) -> bool:
        """Return whether a config namespace exists in the current context."""
        # 所有的组。
        bags = self._config_bags
        # 已发布，并且有这一组。
        return bags is not None and name in bags

    # [略过] 【干什么】调试用：记录或限制每种角色能读哪些配置。
    def _check_role_namespace(self, name: str) -> None:
        # 本进程的角色。
        # Out of line so the mode gate above stays one dead-branch-prunable
        # check under dynamo in the default "off" mode (config_bag runs inside
        # compiled model forwards).
        role = self._publish_role
        # 只记录。
        if _ROLE_NS_MODE == "record":
            # 不在编译过程中。
            if not _is_compiling():
                # 记一笔。
                _record_namespace_read(role, name)
        # 严格检查。
        elif _ROLE_NS_MODE == "enforce" and role is not None:
            # 角色没有登记过。
            if role not in ROLE_NAMESPACE_SETS:
                # 报错。
                raise ValueError(
                    f"publish role {role!r} has no ROLE_NAMESPACE_SETS entry; "
                    "declare its namespace set (None for the full tree)."
                )
            # 允许读的组，None 表示全部允许。
            allowed = ROLE_NAMESPACE_SETS[role]
            # 不在允许范围内。
            if allowed is not None and name not in allowed:
                # 报错。
                raise ValueError(
                    f"config namespace {name!r} is outside the declared set "
                    f"for publish role {role!r} ({sorted(allowed)}). If this "
                    "read is legitimate for the process type, extend "
                    "ROLE_NAMESPACE_SETS; if not, the read belongs in a "
                    "different process or behind a per-instance boundary."
                )

    # 【干什么】发布之后修改配置，并记下是谁改的。
    # [例] override("tokenizer.update_weights", load_format="auto")
    # 分两步：先检查所有字段，全部没问题才写入，不会只改了一半。
    def override(self, source: str, **fields) -> None:
        """Update resolved config leaves without changing the raw input.

        Validate all field names and target bags before writing. Record ``source``
        and the changed fields for provenance.
        """
        # 没有要改的。
        if not fields:
            # 不用做。
            return
        # 所有的组。
        bags = self._config_bags
        # 还没有发布。
        if bags is None:
            # 报错。
            raise ValueError("config not published; cannot override")
        from sglang.srt.arg_groups.arg_utils import namespace_of

        # 字段名 → 属于哪一组。
        nsmap = namespace_of(type(self._server_args))
        # 准备写入的内容。
        targets = []  # (bag, leaf, value) — resolved before any write
        # 第一步：逐个检查。
        for name, value in fields.items():
            # 属于哪一组。
            path = nsmap.get(name)
            # 名字不对。
            if path is None:
                # 报错。
                raise ValueError(
                    f"override: unknown config field {name!r} (no namespace) — "
                    "not a resolved config leaf"
                )
            # 拆开路径。
            parts = path.split(".")
            # 找到顶层组。
            bag = bags.get(parts[0])
            # 没有。
            if bag is None:
                # 报错。
                raise ValueError(f"override: namespace {parts[0]!r} not published")
            # 逐级往下找。
            for seg in parts[1:]:
                # 进入下一级。
                bag = object.__getattribute__(bag, "_subs").get(seg)
                # 没有。
                if bag is None:
                    # 报错。
                    raise ValueError(
                        f"override: subgroup {seg!r} missing under {path!r}"
                    )
            # 组里没有这个字段。
            if name not in bag:
                # 报错。
                raise ValueError(f"override: field {name!r} not projected on {path!r}")
            # 记下来，先不写。
            targets.append((bag, name, value))
        # 第二步：全部没问题，逐个写入。
        for bag, name, value in targets:
            # 写入。
            bag._set(name, value)
        # 记录：谁改的，改了什么。
        self._overrides_log.append((source, dict(fields)))

    # 【干什么】只用字段名读配置，不需要知道它属于哪一组。
    def config_leaf(self, name: str):
        """Read a resolved config leaf by its flat field name."""
        # 所有的组。
        bags = self._config_bags
        # 还没有发布。
        if bags is None:
            # 报错。
            raise ValueError("config not published; cannot read a config leaf")
        from sglang.srt.arg_groups.arg_utils import namespace_of

        # 查出属于哪一组。
        path = namespace_of(type(self._server_args)).get(name)
        # 名字不对。
        if path is None:
            # 报错。
            raise ValueError(f"{name!r} is not a config leaf (no namespace)")
        # 拆开路径。
        parts = path.split(".")
        # 取出顶层组。
        bag = self.config_bag(parts[0])
        # 逐级往下找。
        for seg in parts[1:]:
            # 进入下一级。
            bag = object.__getattribute__(bag, "_subs").get(seg)
            # 没有。
            if bag is None:
                # 报错。
                raise ValueError(f"subgroup {seg!r} missing under {path!r}")
        # 读取字段。
        return getattr(bag, name)

    # 【干什么】返回修改记录。
    def overrides_log(self) -> list:
        """Return ``(source, fields)`` entries with shallow copies of the field dicts."""
        # 复制一份返回，外面修改它不会影响这里。
        return [(source, dict(fields)) for source, fields in self._overrides_log]

    # 【干什么】启动参数 + 之后的修改 = 当前完整配置。/server_info 会用到。
    def resolved_server_args_dict(self, base: dict | None = None) -> dict:
        """Overlay this process's runtime overrides on the resolved startup config.

        ``base`` defaults to ``server_args.resolved_dict()``. Scheduler readbacks
        include these overrides in ``/server_info``'s ``internal_states`` block;
        the top-level fields describe startup config. TokenizerManager separately
        overlays its per-instance model identity.
        """
        # 起点：启动时的配置。
        d = self.server_args.resolved_dict() if base is None else dict(base)
        # 按时间顺序处理每次修改。
        for _source, fields in self._overrides_log:
            # 后改的覆盖先改的。
            d.update(fields)
        # 返回。
        return d

    # [略过] 【干什么】给测试用：临时发布一份假配置。
    def override_server_args(self, **fields) -> _ServerArgsOverride:
        """Publish a temporary dummy config for tests and restore the previous context.

        Use as a context manager or call ``install`` / ``restore`` explicitly.
        Prefer a bag's scoped ``override`` when only existing leaves need changing.
        """
        # 返回一个可以用在 with 里的对象。
        return _ServerArgsOverride(self, fields)


# [略过] 【一句话】给测试用的"临时配置"。进入时发布假配置，离开时恢复原样。
class _ServerArgsOverride:
    """Scoped config override (see ``RuntimeContext.override_server_args``).

    Deliberately a plain class rather than a generator context manager:
    fixtures that live for a whole test case install the override without a
    ``with`` block, and a suspended generator would run its restore whenever
    the garbage collector closes it — un-publishing the active config at a
    nondeterministic point.
    """

    # 原来的状态都备份在这些字段里。
    __slots__ = (
        "_context",
        "_fields",
        "_prev_server_args",
        "_prev_bags",
        "_prev_overrides_log",
        "_prev_publish_role",
        "_prev_parallel_config",
        "_prev_capture",
        "_installed",
    )

    # 只保存参数，还没有生效。
    def __init__(self, context: RuntimeContext, fields: dict):
        # 要修改的对象。
        self._context = context
        # 要改的字段。
        self._fields = fields
        # 是否已经生效。
        self._installed = False

    # 【干什么】让假配置生效。
    def install(self) -> ServerArgs:
        """Publish a fresh dummy-boundary ``ServerArgs`` carrying the
        overrides; returns the published instance."""
        from sglang.srt.server_args import ServerArgs

        # 不能重复使用。
        assert not self._installed, "override_server_args already installed"
        # 起个短名字。
        ctx = self._context
        # 下面 6 行备份原来的状态。原始参数：
        self._prev_server_args = ctx._server_args
        # 整理好的配置：
        self._prev_bags = ctx._config_bags
        # 修改记录：
        self._prev_overrides_log = ctx._overrides_log
        # 角色：
        self._prev_publish_role = ctx._publish_role
        # 并行配置：
        self._prev_parallel_config = ctx.parallel._config
        # 是否用 torch.compile：
        self._prev_capture = ctx.flags.capture.enable_torch_compile
        from sglang.srt.arg_groups.overrides import declare_resolution

        # 创建一份假参数。
        server_args = ServerArgs(model_path="dummy")
        # 补上默认值。
        server_args.resolve_once()
        # 找出写错的名字。下划线开头的除外。
        # Underscore names seed private property caches (the strict guard
        # exempts them); everything else must be a real config field.
        unknown = {name for name in self._fields if not name.startswith("_")} - set(
            type(server_args).__struct_fields__
        )
        # 有写错的。
        if unknown:
            # 报错。
            raise ValueError(
                f"override_server_args: unknown ServerArgs field(s): {sorted(unknown)}"
            )
        # 所有合法的字段名。
        # Declare config fields even when underscore-prefixed; only non-fields seed caches.
        fields = set(type(server_args).__struct_fields__)
        # 要改的字段里，属于正式字段的。
        declared = {n: v for n, v in self._fields.items() if n in fields}
        # 有。
        if declared:
            # 写入。
            declare_resolution(server_args, "override_server_args", **declared)
        # 其余的是内部缓存。
        seeds = {n: v for n, v in self._fields.items() if n not in fields}
        # 逐个处理。
        for name, value in seeds.items():
            # 绕过检查，直接写入。
            msgspec.Struct.__setattr__(server_args, name, value)
        # 发布这份假配置。
        ctx.set_server_args(server_args)
        # 标记为已生效。
        self._installed = True
        # 返回。
        return server_args

    # 【干什么】恢复原来的状态。
    def restore(self) -> None:
        """Reinstate the exact pre-install lifecycle state (or the empty slot)."""
        # 没有生效过。
        if not self._installed:
            # 不用做。
            return
        # 标记为未生效。
        self._installed = False
        # 起个短名字。
        ctx = self._context
        # 下面 6 行写回备份。原始参数：
        ctx._server_args = self._prev_server_args
        # 整理好的配置：
        ctx._config_bags = self._prev_bags
        # 修改记录：
        ctx._overrides_log = self._prev_overrides_log
        # 角色：
        ctx._publish_role = self._prev_publish_role
        # 并行配置：
        ctx.parallel._config = self._prev_parallel_config
        # 是否用 torch.compile：
        ctx.flags.capture.enable_torch_compile = self._prev_capture
        # 清掉备份，不再占用内存。
        self._prev_server_args = None
        # 同上。
        self._prev_bags = None
        # 同上。
        self._prev_overrides_log = None
        # 同上。
        self._prev_parallel_config = None

    # 进入 with 时。
    def __enter__(self) -> ServerArgs:
        # 生效。
        return self.install()

    # 离开 with 时。
    def __exit__(self, *exc) -> None:
        # 恢复。
        self.restore()


_PARALLEL = ParallelContext()
_CONTEXT = RuntimeContext(parallel=_PARALLEL)


# 【干什么】取得整个运行信息对象。下面几个小函数都是取其中一部分。
def get_context() -> RuntimeContext:
    # 模块里的全局变量。
    return _CONTEXT


# 【干什么】取得并行信息：各种大小、编号、通信组。
def get_parallel() -> ParallelContext:
    # 模块里的全局变量。
    return _PARALLEL


# 【干什么】取得原始启动参数。一般应该用 get_schedule() 等，它们是最终生效的值。
def get_server_args() -> ServerArgs:
    # 没有发布时会报错。
    return _CONTEXT.server_args


# 【干什么】取得运行时开关。
def get_flags() -> Flags:
    # 直接返回。
    return _CONTEXT.flags


# 【干什么】取得共用资源。
def get_resources() -> Resources:
    # 直接返回。
    return _CONTEXT.resources


# 【干什么】取得单次前向的开关。
def get_forward() -> ForwardFlags:
    # 直接返回。
    return _CONTEXT.forward


# 【干什么】读取设备相关，例如用哪种显卡、看门狗的超时时间的配置。
# --- Resolved config namespaces -------------------------
# Each returns the top-level snapshot bag; reads are `get_exec().moe.field` etc.
# All fail with ValueError("... not published") until publish has projected them.
# ``parallel`` has no bag getter: ``get_parallel()`` answers its leaves
# directly, alongside the live topology they belong to.
def get_device() -> _ConfigBag:
    # 从全局配置里取出 device 这一组。
    return _CONTEXT.config_bag("device")


# 【干什么】读取模型相关，例如 get_model().model_path的配置。
def get_model() -> _ConfigBag:
    # 从全局配置里取出 model 这一组。
    return _CONTEXT.config_bag("model")


# 【干什么】读取执行相关，例如 CUDA graph、注意力实现、量化的配置。
def get_exec() -> _ConfigBag:
    # 从全局配置里取出 exec 这一组。
    return _CONTEXT.config_bag("exec")


# 【干什么】读取与调度有关的配置，例如 get_schedule().max_running_requests。
def get_schedule() -> _ConfigBag:
    # 从全局配置里取出 schedule 这一组。
    return _CONTEXT.config_bag("schedule")


# 【干什么】读取显存相关，例如 HiCache 的设置的配置。
def get_memory() -> _ConfigBag:
    # 从全局配置里取出 memory 这一组。
    return _CONTEXT.config_bag("memory")


# 【干什么】读取投机解码相关的配置。
def get_spec() -> _ConfigBag:
    # 从全局配置里取出 spec 这一组。
    return _CONTEXT.config_bag("spec")


# 【干什么】读取LoRA 相关的配置。
def get_lora() -> _ConfigBag:
    # 从全局配置里取出 lora 这一组。
    return _CONTEXT.config_bag("lora")


# 【干什么】读取图片、音视频相关的配置。
def get_mm() -> _ConfigBag:
    # 从全局配置里取出 mm 这一组。
    return _CONTEXT.config_bag("mm")


# 【干什么】读取PD 分离和编码分离相关的配置。
def get_disagg() -> _ConfigBag:
    # 从全局配置里取出 disagg 这一组。
    return _CONTEXT.config_bag("disagg")


# 【干什么】读取对外服务相关，例如地址、分词器、流式间隔的配置。
def get_serving() -> _ConfigBag:
    # 从全局配置里取出 serving 这一组。
    return _CONTEXT.config_bag("serving")


# 【干什么】读取日志和指标相关的配置。
def get_observability() -> _ConfigBag:
    # 从全局配置里取出 observability 这一组。
    return _CONTEXT.config_bag("observability")


# --- Per-role namespace sets -------------------------------------------
#
# ``publish(role=...)`` records which process type installed the config; this
# table declares which top-level config namespaces each role reads. ``None``
# means the full tree — either the role genuinely needs everything (scheduler)
# or its deployment shape has not been audited yet (restrict only what smoke
# coverage can verify). ``parallel`` is served by ``get_parallel()`` and
# every process legitimately reads topology config, so it is not in this table.
#
# ``SGLANG_ROLE_NAMESPACES`` selects the mode (read once at import):
#   off      (default) no bookkeeping, zero overhead;
#   record   audit mode — collect (role, namespace) reads per process and dump
#            them at exit (the data that seeds this table). Reads made inside
#            torch.compile-traced code are NOT observed (recording is pruned
#            under tracing to keep capture legal) — run audits with
#            compilation disabled before restricting a role.
#   enforce  fail closed — a bag read outside the role's declared set raises.
ROLE_NAMESPACE_SETS: dict[str, frozenset[str] | None] = {
    # Reads (almost) everything by design — the model-executing process.
    "scheduler": None,
    "test": None,
    "dp_controller": frozenset(
        {"exec", "parallel", "device", "disagg", "observability", "serving"}
    ),
    # Keep unrestricted until multimodal, LoRA, disaggregation, and gRPC reads are audited.
    "tokenizer": None,
    # Deployment shapes not exercised locally; audit before restricting.
    "detokenizer": None,
    "encoder": None,
    "expert_backup": None,
    "weight_cache_daemon": None,
    # The diffusion GPU worker runs a model and publishes a placeholder so
    # shared SRT reads do not fail closed; declared full for that reason.
    "diffusion_gpu_worker": None,
}


# [略过] 【干什么】检查调试模式的名字是否正确。
def _validated_role_ns_mode(value: str) -> str:
    # 去掉空格，变成小写。
    mode = value.strip().lower()
    # 不是三种之一。
    if mode not in ("off", "record", "enforce"):
        # 报错。写错时如果默默当成关闭，会让人以为检查已经生效。
        raise ValueError(
            f"SGLANG_ROLE_NAMESPACES={value!r} is not one of off / record / "
            "enforce — refusing to guess (a typo here would silently disable "
            "enforcement)."
        )
    # 返回。
    return mode


# [略过] 【干什么】从环境变量读取调试模式，默认 off。
def _role_ns_mode_from_env() -> str:
    # Resolved once at import so the config_bag gate stays a dynamo-prunable
    # constant; validated fail-loud here (EnvStr accepts any string, so a typo
    # would otherwise silently read as "off").
    from sglang.srt.environ import envs

    # 读取并检查。
    return _validated_role_ns_mode(envs.SGLANG_ROLE_NAMESPACES.get())


_ROLE_NS_MODE = _role_ns_mode_from_env()
_RECORDED_NS_READS: set[tuple[str | None, str]] = set()
_RECORD_DUMP_REGISTERED = False


# [略过] 【干什么】当前是否在 torch.compile 的编译过程中。
def _is_compiling() -> bool:
    # Recording has Python side effects (set mutation, file I/O, atexit) that
    # must never run under tracing; torch.compiler.is_compiling() is dynamo's
    # sanctioned probe. The function-level import keeps this module
    # import-light; a sys.modules lookup here breaks fullgraph tracing (dynamo
    # enumerates the dict, which other imports mutate mid-trace).
    import torch

    # PyTorch 提供的判断方法。
    return torch.compiler.is_compiling()


# [略过] 【干什么】保证程序退出时会打印记录，只登记一次。
def _ensure_record_dump_registered() -> None:
    # 要修改模块级的变量。
    global _RECORD_DUMP_REGISTERED
    # 还没登记过。
    if not _RECORD_DUMP_REGISTERED:
        # 标记。
        _RECORD_DUMP_REGISTERED = True
        import atexit

        # atexit：程序退出时自动执行。
        atexit.register(_dump_recorded_namespace_reads)


# [略过] 【干什么】把一条记录写到文件。
def _append_role_ns_out(role: str | None, name: str) -> None:
    # Persist immediately: worker processes are routinely torn down with
    # signals that skip atexit, and the audit must survive that.
    from sglang.srt.environ import envs

    # 写到哪个文件。
    out = envs.SGLANG_ROLE_NAMESPACES_OUT.get()
    # 没有设置。
    if not out:
        # 不用写。
        return
    try:
        # 以追加方式打开。
        with open(out, "a") as f:
            # 写一行：角色和配置组名。
            f.write(f"{role} {name}\n")
    # 写失败。
    except OSError as e:
        # 只打印提示，不影响程序运行。
        # The entry stays in the in-memory set; the exit summary still covers it.
        print(
            f"[role-namespaces] pid={os.getpid()} failed to append "
            f"({role}, {name}) to {out!r}: {e}",
            file=sys.stderr,
            flush=True,
        )


# [略过] 【干什么】记录"某个角色读了某组配置"。
def _record_namespace_read(role: str | None, name: str) -> None:
    # 已经记过。
    if (role, name) in _RECORDED_NS_READS:
        # 不用重复。
        return
    # 记到内存里。
    _RECORDED_NS_READS.add((role, name))
    # 写到文件。
    _append_role_ns_out(role, name)
    # 登记退出时要打印。
    _ensure_record_dump_registered()


# [略过] 【干什么】程序退出时，打印每种角色读过哪些配置。
def _dump_recorded_namespace_reads() -> None:
    """Emit the record-mode audit: one line per role with the namespaces its
    process actually read (multi-process runs dump once per process). The
    process's own publish role is always included, so a zero-read role emits
    an (empty) line rather than being indistinguishable from a process where
    recording never ran."""
    # 角色 → 读过的组。
    by_role: dict = {}
    # 本进程的角色。
    own_role = _CONTEXT._publish_role
    # 有角色。
    if own_role is not None:
        # 先放一个空的，这样什么都没读过也能看到。
        by_role.setdefault(own_role, set())
    # 逐条处理。
    for role, name in _RECORDED_NS_READS:
        # "-" 是发布时的标记，不是真正的读取。
        if name == "-":  # publish-time marker, not a namespace read
            # 只登记角色。
            by_role.setdefault(role, set())
            # 处理下一条。
            continue
        # 加到对应的角色里。
        by_role.setdefault(role, set()).add(name)
    # 按角色排序后打印。
    for role in sorted(by_role, key=str):
        # 每种角色一行。
        print(
            f"[role-namespaces] pid={os.getpid()} role={role} "
            f"read={','.join(sorted(by_role[role]))}",
            file=sys.stderr,
            flush=True,
        )


# 【干什么】把最终配置安装到本进程，之后任何地方都能用 get_schedule() 等读取。
# 【何时被调用】每个进程启动时各调用一次：role 分别是 tokenizer、scheduler、detokenizer。
# 【输入 / 输出】ranks 只有调度器进程需要，说明"我是第几份切片、用哪张卡"。
# 【副作用】覆盖本进程的全局配置。
#
# [图] 一个参数从命令行到被使用：
#
#   --chunked-prefill-size (not given)
#         |
#         v
#   ServerArgs            chunked_prefill_size = None      raw user input
#         | resolve_once(): fill defaults by GPU memory, model, ...
#         v
#   publish()             chunked_prefill_size = 8192      (example)
#         |
#         v
#   get_schedule().chunked_prefill_size
#
# [对照 nano-vllm] 对应 Config 数据类。
#   区别：nano-vllm 把 config 对象一层层传下去；这里放成进程内的全局配置，随处可读。
# [坑] 想知道参数的真实值，要看 get_xxx()，不要看 get_server_args()，后者是用户原始输入。
def publish(
    # 启动参数。
    server_args,
    *,
    # 本进程的角色：tokenizer、scheduler 或 detokenizer 等。
    role: str,
    # 目前没有使用。
    hf_config: Any = None,
    # 本进程的编号和 GPU。只有调度器进程才需要传。
    ranks: SpawnRanks | None = None,
) -> RuntimeContext:
    """Install process-wide config for this OS process.

    Records the process ``role`` — one of the ``ROLE_NAMESPACE_SETS`` keys,
    which is the one place the roles are enumerated — and
    projects the config bags. Draft workers skip publish (they must not clobber
    the target). ``role`` is provenance, and — when ``SGLANG_ROLE_NAMESPACES``
    is ``enforce`` — the key into ``ROLE_NAMESPACE_SETS`` for fail-closed
    namespace-read enforcement (``record`` audits the reads instead).
    ``hf_config`` is accepted for forward-compat and currently unused.

    ``ranks`` supplies launcher placement for roles that participate in the
    parallel topology. Without it, rank reads require an explicit override,
    except for ``attn_dcp_rank=0`` when DCP is disabled.

    A process holds at most one live config: the bags always describe the
    engine running now. Re-publish is allowed and is **last-publish-wins**
    (bags re-projected, provenance reset, role overwritten), which is what
    lets one process rebuild an engine after shutting the previous one down.
    """
    # 真正的工作在 _configure_context。_CONTEXT 是本进程唯一的全局配置对象。
    return _configure_context(_CONTEXT, server_args, role=role, ranks=ranks)


# [略过] 【干什么】创建一份独立的运行信息，不影响当前进程正在用的。
def create_context(
    # 启动参数、角色、编号。
    server_args, *, role: str, ranks: SpawnRanks | None = None
) -> RuntimeContext:
    """Build a model-owned context without replacing the active process config."""
    # 创建空的。
    context = RuntimeContext(parallel=ParallelContext())
    # 填入配置。
    return _configure_context(context, server_args, role=role, ranks=ranks)


# [略过] 【干什么】临时切换到另一份运行信息，离开 with 时换回来。
# [并发] 它修改的是全局变量，所以不能多个线程同时用。
@contextmanager
def use_context(context: RuntimeContext):
    """Activate a model context for serialized embedded SRT work.

    Like process group scopes, this changes process globals and requires the
    caller to serialize model execution. It does not isolate concurrent threads.
    The previous context is restored by identity without re-projecting its bags.
    """
    # 要修改模块级的变量。
    global _CONTEXT, _PARALLEL
    # 备份。
    previous_context, previous_parallel = _CONTEXT, _PARALLEL
    # 换成新的。
    _CONTEXT, _PARALLEL = context, context.parallel
    try:
        # 执行 with 里的代码。
        yield context
    # 不管有没有出错。
    finally:
        # 换回来。
        _CONTEXT, _PARALLEL = previous_context, previous_parallel


# 【干什么】publish 的主体：保存参数 → 记录角色 → 算出本进程在各个并行组里的编号。
# 【何时被调用】publish 里；另外 create_context 也会用它。
def _configure_context(
    # 要写入的配置对象、启动参数、角色、编号。
    context, server_args, *, role: str, ranks: SpawnRanks | None = None
) -> RuntimeContext:
    # [略过] 严格模式下，角色必须事先登记过。默认模式不检查。
    if _ROLE_NS_MODE == "enforce" and role not in ROLE_NAMESPACE_SETS:
        # 没登记过就报错。
        # Fail closed at publish time, not at the first stray read.
        raise ValueError(
            f"publish role {role!r} has no ROLE_NAMESPACE_SETS entry; declare "
            "its namespace set (None for the full tree)."
        )
    # 补全参数。之前执行过就直接跳过。
    server_args.resolve_once()
    # 取出"上次发布后又临时改过哪些配置"，这次发布会让它们失效。
    discarded = context.overrides_log()
    # 保存参数，并按类别整理成一组组配置，供 get_schedule() 等读取。
    context.set_server_args(server_args)
    # 确实有被丢掉的修改，
    if discarded:
        logger.warning(
            "publish(role=%s) re-projected the config bags and dropped %d "
            "override(s) taken since the last publish: %s",
            role,
            len(discarded),
            ", ".join(
                f"{source}({', '.join(sorted(fields))})" for source, fields in discarded
            ),
        )
    # 记下角色。
    context._publish_role = role
    # [略过] 没有开启解码上下文并行，
    # Disabled DCP has rank zero even in processes without a rank bundle.
    if not context.parallel.dcp_enabled:
        # 编号固定为 0。
        context.parallel.override_permanently(attn_dcp_rank=0)
    # 记下本进程用哪张 GPU，没有给编号时是 None。
    # The device is assigned by the launcher; it is not a config field.
    context.config_bag("device")._set(
        # 写入的名字和值。
        "gpu_id", ranks.gpu_id if ranks is not None else None
    )
    # 只有调度器这类进程才会传 ranks。
    if ranks is not None:
        # 取出并行配置。
        parallel = context.parallel
        # 由一个全局编号，推算出在各个并行组里的编号。
        placement = derive_spawn_ranks(
            # 全局编号。
            world_rank=ranks.world_rank,
            # 以下是各个并行组的大小。张量并行：
            tp_size=parallel.tp_size,
            # [略过] 弹性扩容时的编号偏移：
            ep_join_rank_offset=parallel.ep_join_rank_offset,
            # [略过] 注意力层的上下文并行：
            attn_cp_size=parallel.attn_cp_size,
            # 注意力层的张量并行：
            attn_tp_size=parallel.attn_tp_size,
            # [略过] MoE 层的数据并行：
            moe_dp_size=parallel.moe_dp_size,
            # [略过] MoE 层的专家并行。
            moe_ep_size=parallel.moe_ep_size,
        )
        # [略过] 特殊情况：上下文并行的组更大时，
        # MoE-DP aliases the attention-CP group when CP is wider.
        if parallel.moe_dp_size < parallel.attn_cp_size:
            # 两者使用相同的编号。
            placement["moe_dp_rank"] = placement["attn_cp_rank"]
        # 第几份 DP 副本，没有 DP 控制器时是 None。
        # `None` means no data-parallel controller.
        placement["dp_rank"] = ranks.dp_rank
        # 启动时的全局编号。
        placement["launch_world_rank"] = ranks.world_rank
        # 再算出注意力层的编号，is_scheduler_io_rank 会用到。
        placement.update(_attention_ranks(parallel, placement["tp_rank"]))
        # [略过] 开启了解码上下文并行，
        # DCP groups are contiguous slices of a TP group.
        if parallel.dcp_enabled:
            # 按顺序分组，取余数就是组内编号。
            placement["dcp_rank"] = placement["tp_rank"] % parallel.dcp_size
        # 没有开启时是 0。
        placement["attn_dcp_rank"] = placement.get("dcp_rank", 0)
        # 把算好的编号写进配置，之后任何地方都能读到。
        parallel.override_permanently(**placement)
        # 检查这些编号是否互相矛盾。
        _validate_parallel(parallel, "publish")
    # [略过] 调试模式：记录每种角色读了哪些配置。
    if _ROLE_NS_MODE == "record":
        # 先记一条空记录。
        # The '-' marker distinguishes a zero-read role from a process where
        # recording never ran (signal teardown skips atexit).
        _record_namespace_read(role, "-")
        # 在标准错误里打印提示。
        print(
            f"[role-namespaces] pid={os.getpid()} role={role} recording; note: "
            "reads inside torch.compile-traced code are not observed — audit "
            "with compilation disabled before restricting a role.",
            file=sys.stderr,
            flush=True,
        )
    # 返回配置对象。
    return context


# 【干什么】算出本进程在注意力组里的两个编号。
def _attention_ranks(parallel, tp_rank: int) -> dict:
    """Derive attention ranks from the configured widths and the TP rank."""
    # 用前面的公式计算。
    attn_tp_rank, attn_dp_rank = derive_attention_ranks(
        # TP 编号。
        tp_rank=tp_rank,
        # 注意力 TP 的大小。
        attn_tp_size=parallel.attn_tp_size,
        # 注意力 CP 的大小。
        attn_cp_size=parallel.attn_cp_size,
    )
    # 组成字典返回。
    return {"attn_tp_rank": attn_tp_rank, "attn_dp_rank": attn_dp_rank}


# 【干什么】确认"配置已经由进程入口发布过，而且就是这一份"。
# 【何时被调用】TokenizerManager 等对象的 __init__ 里。
# 为什么只检查、不顺手发布一次：重复发布会丢掉之前的修改。
def assert_published(server_args, *, role: str) -> RuntimeContext:
    """Require this record and role to have been published by the process entry.

    Re-publishing here would discard runtime overrides and their provenance.
    """
    # 参数是同一个对象，角色也对。
    if _CONTEXT._server_args is server_args and _CONTEXT._publish_role == role:
        # 没问题。
        return _CONTEXT
    # 根本没有发布过。
    if _CONTEXT._server_args is None:
        # 记下原因。
        detail = "nothing is published in this process"
    # 发布的是另一份参数。
    elif _CONTEXT._server_args is not server_args:
        # 记下原因。
        detail = (
            "a different record is published "
            f"(role={_CONTEXT._publish_role!r}); this constructor was handed "
            "one the process never published"
        )
    # 角色不对。
    else:
        # 记下原因。
        detail = (
            f"this record is published under role "
            f"{_CONTEXT._publish_role!r}, not {role!r}"
        )
    # 报错，并告诉开发者应该在进程入口发布。
    raise RuntimeError(
        f"config not published for role {role!r}: {detail}. The process entry "
        "publishes -- add publish(server_args, role=...) there rather than "
        "publishing from a constructor."
    )


# 【干什么】返回本进程的角色。
def publish_role() -> str | None:
    """The role recorded by the last ``publish`` (None for a legacy set)."""
    # 没有发布过就是 None。
    return _CONTEXT._publish_role


# 【干什么】取得一个 GPU stream，没有就新建。
def get_stream(name: str) -> Any:
    # 交给全局对象。
    return _CONTEXT.get_stream(name)


# 【干什么】直接指定某个名字用哪个 stream。
def set_stream(name: str, stream: Any) -> Any:
    # 交给全局对象。
    return _CONTEXT.set_stream(name, stream)


# 【干什么】取得一个长期使用的张量，没有就新建。
def get_buffer(name: str, factory: Any) -> Any:
    # 交给全局对象。
    return _CONTEXT.get_buffer(name, factory)


_GLOBAL_DWDP_MANAGER: Any = None


# [略过] 【干什么】取得 DWDP 管理器。
def get_global_dwdp_manager() -> Any:
    # 模块里的全局变量。
    return _GLOBAL_DWDP_MANAGER


# [略过] 【干什么】设置 DWDP 管理器。
def set_global_dwdp_manager(manager: Any) -> None:
    # 要修改模块级的变量。
    global _GLOBAL_DWDP_MANAGER
    # 写入。
    _GLOBAL_DWDP_MANAGER = manager


# 【干什么】把一组开关里的所有值复制出来，包括里面嵌套的组。
def _group_leaves(group: _FlagGroupBase) -> dict[str, Any]:
    """The leaf values of a flag group, recursively."""
    # 存放结果。
    leaves: dict[str, Any] = {}
    # 逐个字段处理。
    for name in type(group).__struct_fields__:
        # 取值。
        value = getattr(group, name)
        # 里面还是一组开关。
        if isinstance(value, _FlagGroupBase):
            # 继续往里复制。
            leaves[name] = _group_leaves(value)
        # 是字典或列表。
        elif isinstance(value, (dict, list)):
            # 复制一份，否则原来的被修改时，备份也会跟着变。
            leaves[name] = type(value)(value)
        # 普通的值。
        else:
            # 直接保存。
            leaves[name] = value
    # 返回。
    return leaves


# 【干什么】把复制出来的值写回去，和上一个函数相反。
def _restore_leaves(group: _FlagGroupBase, leaves: dict[str, Any]) -> None:
    # 逐个字段处理。
    for name, value in leaves.items():
        # 现在的值。
        current = getattr(group, name)
        # 是一组开关。
        if isinstance(current, _FlagGroupBase):
            # 继续往里写。
            _restore_leaves(current, value)
        # 是字典。
        elif isinstance(current, dict):
            # 清空原来的。
            current.clear()
            # 填入备份的。不换新对象，因为别处可能还拿着旧对象。
            current.update(value)
        # 是列表。
        elif isinstance(current, list):
            # [:] 表示替换里面的内容，列表对象不变。
            current[:] = value
        # 普通的值。
        else:
            # 直接写入。
            setattr(group, name, value)


# 【干什么】保存当前的全部运行信息。
# 【何时被调用】启动引擎之前。启动失败时可以恢复，不影响下一次启动。
def snapshot_context() -> dict[str, Any]:
    """Everything a publish replaces, so a failed launch can put it back.

    Enumerated from ``__slots__`` rather than listed by hand: a hand-picked copy
    of context state is one field behind the day a slot is added, and the copy
    that silently drops one is worse than none. Flag groups are snapshotted by
    leaf, not by reference: publish writes *into* the same ``Flags`` object
    (``capture.enable_torch_compile``), so a reference held here would already
    carry the failed launch's value by the time it is put back.
    """
    # 存放备份。
    state: dict[str, Any] = {}
    # 逐个字段处理。直接遍历 __slots__，以后加了新字段也不会漏。
    for name in RuntimeContext.__slots__:
        # 并行信息在后面单独处理。
        if name == "parallel":
            # 跳过。
            continue
        # 取值。
        value = getattr(_CONTEXT, name)
        # 是一组开关。
        if isinstance(value, _FlagGroupBase):
            # 同时保存对象本身和里面的值。
            state[name] = (value, _group_leaves(value))
        # 是列表。
        elif isinstance(value, list):
            # 复制一份。
            state[name] = list(value)
        # 其他。
        else:
            # 直接保存。
            state[name] = value
    # 并行信息：逐个字段保存。
    state["__parallel__"] = {
        name: getattr(_CONTEXT.parallel, name)
        for name in type(_CONTEXT.parallel).__slots__
    }
    # [略过] DWDP 管理器。
    state["__dwdp__"] = get_global_dwdp_manager()
    # 返回备份。
    return state


# 【干什么】恢复之前保存的运行信息。
def restore_context(state: dict[str, Any]) -> None:
    """Put back what ``snapshot_context`` captured."""
    # 逐个字段处理。
    for name in RuntimeContext.__slots__:
        # 并行信息在后面单独处理。
        if name == "parallel":
            # 跳过。
            continue
        # 取出备份。
        value = state[name]
        # 是一组开关。
        if isinstance(value, tuple) and isinstance(value[0], _FlagGroupBase):
            # 拆成对象和里面的值。
            group, leaves = value
            # 放回对象。
            setattr(_CONTEXT, name, group)
            # 再写回里面的值。
            _restore_leaves(group, leaves)
        # 其他。
        else:
            # 直接写回。
            setattr(_CONTEXT, name, value)
    # 并行信息：逐个字段恢复。
    for name, value in state["__parallel__"].items():
        # 写回。
        setattr(_CONTEXT.parallel, name, value)
    # [略过] DWDP 管理器。
    set_global_dwdp_manager(state["__dwdp__"])


# 【干什么】全部清空，回到刚启动的样子。主要给测试用。
def reset_context() -> None:
    """Clear published configuration, parallel overrides, flags, and resources.

    Used for test teardown and runtime lifecycle reset.
    """
    # 清空原始参数。
    _CONTEXT._server_args = None
    # 清空配置。
    _CONTEXT._config_bags = None
    # 清空修改记录。
    _CONTEXT._overrides_log = []
    # 清空角色。
    _CONTEXT._publish_role = None
    # 清空并行配置。
    _CONTEXT.parallel._config = None
    # 清空编号和通信组。
    _CONTEXT.parallel.clear_stamp()
    # 换成新的开关。
    _CONTEXT.flags = Flags()
    # 换成新的资源登记表。
    _CONTEXT.resources = Resources()
    # 换成新的前向开关。
    _CONTEXT.forward = ForwardFlags()
    # [略过] 清空 DWDP 管理器。
    set_global_dwdp_manager(None)


# [略过] 【干什么】是否用高速传输引擎从别的实例加载权重。
def remote_instance_transfer_engine_enabled(load_format: str | None = None) -> bool:
    """Check transfer-engine loading against current model config.

    ``load_format`` can override the process value for a draft runner.
    """
    from sglang.srt.arg_groups.overrides import remote_instance_transfer_engine_of

    # 按模型配置判断。
    return remote_instance_transfer_engine_of(get_model(), load_format)


# 【干什么】一次 prefill 最多会处理多少个 token，用来决定缓冲区要多大。
def max_prefill_buffer_tokens() -> int:
    """Return the registered prefill ceiling, or derive it from current config.

    PP dynamic chunking can grow toward ``max_prefill_tokens`` and probe at 1.25x.
    """
    # 调度配置。
    schedule = get_schedule()
    # chunk 大小：长 prompt 会切成一段段处理，这是每段的长度。没开启时是 0。
    chunked = (
        schedule.chunked_prefill_size
        if schedule.chunked_prefill_size and schedule.chunked_prefill_size > 0
        else 0
    )
    # 起点：一段的长度。
    tokens = chunked
    # [略过] 流水线并行并且开了动态 chunk 大小。
    if schedule.enable_dynamic_chunking and get_parallel().pp_size > 1 and chunked:
        # [略过] 可能会更大，取三者中最大的。
        tokens = max(
            tokens, schedule.max_prefill_tokens or 0, math.ceil(chunked * 1.25)
        )
    # 再和模型登记的上限比较，得出最终值。
    return prefill_buffer_ceiling_of(get_server_args(), tokens)


# 【干什么】估算要给前向的中间结果留多少显存，单位 MB。
# 为什么：显存 = 权重 + KV 缓存 + 中间结果。KV 缓存给得太多，前向时就会显存不足。
def pre_capture_activation_reserve_mb(gpu_mem: float | None) -> float:
    """Return the activation reserve in MB before CUDA graph capture, using current config."""
    # 调度配置。
    schedule = get_schedule()
    # [略过] PD 分离的 decode 端：不做 prefill，每步 token 很少。
    if get_disagg().disaggregation_mode == "decode":
        # [略过] 最多同时运行多少条请求。
        running_requests = (
            schedule.max_running_requests
            or get_exec().graph.cuda_graph_config.decode.max_bs
            or 1
        )
        # [略过] 每条请求每步处理几个 token，至少按 2048 算。
        activation_tokens = max(
            running_requests * (get_spec().speculative_num_draft_tokens or 1), 2048
        )
    # 开了分段 prefill。
    elif schedule.chunked_prefill_size > 0:
        # 一步最多处理一段，至少按 2048 算。
        activation_tokens = max(schedule.chunked_prefill_size, 2048)
    # 没开分段。
    else:
        # 按一次 prefill 的上限算。
        activation_tokens = max(schedule.max_prefill_tokens, 2048)
    # 并行信息。
    parallel = get_parallel()
    # 经验公式：固定 512 MB + 每个 token 1.5 MB + 每张卡 128 MB。
    # [例] 8192 个 token，1 张卡 → 512 + 12288 + 128 = 12928 MB，约 12.6 GB
    reserved_mem = (
        512 + activation_tokens * 1.5 + parallel.tp_size * parallel.pp_size / 8 * 1024
    )
    # 显卡大于 60 GB。
    if gpu_mem is not None and gpu_mem > 60 * 1024:
        # 至少留 10 GB。
        reserved_mem = max(reserved_mem, 10 * 1024)
    # 返回。
    return reserved_mem


# Platform probes work before publication and support scoped overrides.

_PLATFORM_PROBES: Dict[str, str] = {
    "is_cuda": "is_cuda",
    "is_hip": "is_hip",
    "is_npu": "is_npu",
    "is_xpu": "is_xpu",
    "is_musa": "is_musa",
    "is_maca": "is_maca",
    "is_mps": "is_mps",
    "is_mlu": "is_mlu",
    "is_sail": "is_sail",
    "is_sm90": "is_sm90_supported",
    "is_sm100": "is_sm100_supported",
    "is_sm100_or_sm110": "is_sm100_or_sm110_supported",
    "is_sm110": "is_sm110_supported",
    "is_sm120": "is_sm120_supported",
    "is_blackwell": "is_blackwell_supported",
    "is_gfx95": "is_gfx95_supported",
    "is_hopper_with_cuda_12_3": "is_hopper_with_cuda_12_3",
    "has_amx": "cpu_has_amx_support",
    "has_flashinfer": "is_flashinfer_available",
}

# Not yes/no facts, same address.
_PLATFORM_VALUES: Dict[str, str] = {
    "device_sm": "get_device_sm",
    "device_capability": "get_device_capability",
}


# 【一句话】这台机器的硬件信息，例如"是不是 NVIDIA 显卡"。
# 用 get_platform().is_cuda 这样的写法读取，publish 之前也能用。
class PlatformContext:
    """The machine's own facts, with one place to override them.

    Every name maps to a probe in `utils.device`; the probes are
    `lru_cache`-d, so reading through here costs a call and a dict lookup
    (~26 ns) rather than a device query.
    """

    # 只有一个字段：测试时临时改掉的值。
    __slots__ = ("_overrides",)

    # 创建时是空的。
    def __init__(self) -> None:
        # 用 object.__setattr__ 是因为本类禁止直接赋值。
        object.__setattr__(self, "_overrides", {})

    # 【干什么】读取一项硬件信息。
    def __getattr__(self, name: str) -> Any:
        # 找到负责检测它的函数名。
        probe = _PLATFORM_PROBES.get(name) or _PLATFORM_VALUES.get(name)
        # 没有这一项。
        if probe is None:
            # 列出所有合法的名字。
            known = sorted(set(_PLATFORM_PROBES) | set(_PLATFORM_VALUES))
            # 报错。
            raise AttributeError(
                f"unknown platform fact {name!r}; known: {', '.join(known)}"
            )
        # 临时改掉的值。
        overrides = self._overrides
        # 有。
        if name in overrides:
            # 优先使用。
            return overrides[name]
        from sglang.srt.utils import device as _device

        # 真正检测。检测函数会缓存结果，不会反复查询硬件。
        return getattr(_device, probe)()

    # 【干什么】禁止直接赋值。
    def __setattr__(self, name: str, value: Any) -> None:
        # 报错，提示用 override_platform。
        raise AttributeError(
            "platform facts are not assigned; use "
            "`sglang.srt.runtime_context.override_platform(...)` so every "
            "reader agrees"
        )

    # 【干什么】临时修改硬件信息，返回恢复时需要的备份。
    def _install(self, **facts: Any) -> Dict[str, Any]:
        # 找出写错的名字。
        unknown = set(facts) - set(_PLATFORM_PROBES) - set(_PLATFORM_VALUES)
        # 有写错的。
        if unknown:
            # 报错。
            raise ValueError(f"unknown platform fact(s): {sorted(unknown)}")
        # 取出存放修改的字典。
        overrides = object.__getattribute__(self, "_overrides")
        # 之前就改过的，备份旧值。
        previous = {k: overrides[k] for k in facts if k in overrides}
        # 之前没改过的，记下名字，恢复时要删掉。
        missing = [k for k in facts if k not in overrides]
        # 写入。
        overrides.update(facts)
        # 返回备份。
        return {"previous": previous, "missing": missing}

    # 【干什么】恢复。
    def _restore(self, saved: Dict[str, Any]) -> None:
        # 取出存放修改的字典。
        overrides = object.__getattribute__(self, "_overrides")
        # 写回旧值。
        overrides.update(saved["previous"])
        # 之前没有的。
        for k in saved["missing"]:
            # 删掉。
            overrides.pop(k, None)


_PLATFORM = PlatformContext()


# 【干什么】取得硬件信息对象。
def get_platform() -> PlatformContext:
    """The machine's facts. Answers before publish, unlike a config bag."""
    # 模块里的全局变量。
    return _PLATFORM


# [略过] 【一句话】给测试用：假装这是另一种机器。
class _PlatformOverride:
    """Scoped platform override: `with override_platform(is_sm100=True): ...`"""

    # 只允许有这两个字段。
    __slots__ = ("_facts", "_saved")

    # 只保存参数，还没有生效。
    def __init__(self, **facts: Any) -> None:
        # 要假装的内容。
        self._facts = facts
        # 备份，生效后才有。
        self._saved = None

    # 让它生效。
    def install(self) -> PlatformContext:
        # 修改，并保存备份。
        self._saved = _PLATFORM._install(**self._facts)
        # 返回硬件信息对象。
        return _PLATFORM

    # 恢复。
    def restore(self) -> None:
        # 确实生效过。
        if self._saved is not None:
            # 恢复。
            _PLATFORM._restore(self._saved)
            # 清空备份，避免重复恢复。
            self._saved = None

    # 进入 with 时。
    def __enter__(self) -> PlatformContext:
        # 生效。
        return self.install()

    # 离开 with 时。
    def __exit__(self, *exc: Any) -> None:
        # 恢复。
        self.restore()

    # 也可以当装饰器用：@override_platform(...)。
    def __call__(self, fn: Any) -> Any:
        """Also usable as a decorator, like the `patch` it replaces.

        A fresh scope per call: the same object decorating two tests must not
        share one saved state.
        """
        import functools

        # 复制一份参数。
        facts = dict(self._facts)

        # 保留原函数的名字和说明。
        @functools.wraps(fn)
        # 包装后的函数。
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # 每次调用都新建一个，互不影响。
            with _PlatformOverride(**facts):
                # 执行原函数。
                return fn(*args, **kwargs)

        # 返回包装后的函数。
        return wrapper


# [略过] 【干什么】创建上面的对象。
def override_platform(**facts: Any) -> _PlatformOverride:
    """Say what kind of machine this is, once, for every reader."""
    # 直接创建。
    return _PlatformOverride(**facts)


# Derived config accessors use the process model (the target during speculation).


# [略过] 【干什么】Mamba 类模型每隔多少个 token 可以存一次状态。
def mamba_cache_chunk_size() -> int:
    """The caching point granularity for mamba state: ``max(the model's mamba
    chunk size, page_size)``. Cached on the config after the first call."""
    from sglang.srt.arg_groups.overrides import mamba_cache_chunk_size as _of

    # 按启动参数计算。
    return _of(get_server_args())


# [略过] 【干什么】Mamba 状态要存在哪些位置，前缀缓存才能用上。
def mamba_checkpoint_grid(tree_page: int) -> int:
    """The granularity a donated mamba checkpoint's depth must land on so the
    radix tree can name it. Pass the page the tree actually allocates on: DCP
    widens it past ``mamba_cache_chunk_size``, and deriving that here would be a
    second copy of a predicate that already lives in the cache builder."""
    # 取两者的最小公倍数，这样两边的边界都能对齐。
    return math.lcm(mamba_cache_chunk_size(), tree_page)


# [略过] 【干什么】同上，用于 decode 阶段存的状态。
def mamba_track_grid(tree_page: int) -> int:
    """The same granularity for a decode-donated checkpoint, which additionally
    has to land on the requested ``mamba_track_interval``."""
    # 再和用户设的间隔取最小公倍数。
    return math.lcm(
        mamba_checkpoint_grid(tree_page), get_exec().mamba.mamba_track_interval
    )


# [略过] 【干什么】投机解码一次最多猜多少个 token。
def max_speculative_num_draft_tokens() -> int | None:
    """The largest draft-token count speculative decoding may use.

    Adaptive algorithms may switch to a longer state after the scheduler
    reserves KV for the next decode batch, so include the capacity captured
    when the resolved configuration was published.
    """
    # 投机解码的配置。
    spec = get_spec()
    # 取"现在的数量"和"启动时的上限"中较大的，都没有就是 None。
    return max(
        (
            bound
            for bound in (
                spec.speculative_num_draft_tokens,
                spec.max_speculative_num_draft_tokens,
            )
            if bound is not None
        ),
        default=None,
    )


# [略过] 【干什么】模型是否使用 MLA（一种省显存的注意力，DeepSeek 在用）。
def uses_mla_backend() -> bool:
    """Whether this process's model runs the MLA attention path."""
    from sglang.srt.arg_groups.model_override_base import use_mla_backend

    # 按启动参数判断。
    return use_mla_backend(get_server_args())


# 【干什么】prefill 和 decode 分别用哪种注意力实现，两者可以不同。
def attention_backends() -> tuple:
    """The configured ``(prefill, decode)`` backend pair, split fields falling
    back to ``attention_backend``.

    All three inputs are ``exec.kernel`` leaves, so this derives from the bags
    and follows a post-publish override; ``overrides.attention_backends_of``
    is the pre-publish equivalent the resolution pipeline uses. A built runner
    stamps its own resolved pair (``ModelRunner.prefill_attention_backend_str``);
    read that when there is a runner in hand.
    """
    from sglang.srt.arg_groups.model_override_base import attention_backends_of

    # 从配置里读取。
    return attention_backends_of(get_exec().kernel)


# 【干什么】取得模型配置，只解析一次。
def process_model_config():
    """The process's ``ModelConfig`` (built once from the published config)."""
    from sglang.srt.arg_groups.model_override_base import model_config_of

    # 按启动参数取得。
    return model_config_of(get_server_args())


# [略过] 【干什么】是否报告 MoE 专家的负载是否均匀。
def reports_expert_balancedness() -> bool:
    """Whether the expert-balancedness report is on at all.

    `overrides.should_report_expert_balancedness` is the pre-publish equivalent.
    """
    # 不是关闭就算。
    return get_exec().moe.expert_balancedness_report_mode != "off"


# [略过] 【干什么】是否写到日志。
def logs_expert_balancedness_to_server_log() -> bool:
    """Whether the balancedness report goes to the server log."""
    # 两种设置都会写日志。
    return get_exec().moe.expert_balancedness_report_mode in ("server_log", "both")


# [略过] 【干什么】是否写到 Prometheus 指标。
def exports_expert_balancedness_to_prometheus() -> bool:
    """Whether the balancedness report goes to Prometheus."""
    # 两种设置都会写指标。
    return get_exec().moe.expert_balancedness_report_mode in ("prometheus", "both")


# [略过] 【干什么】一次前向最多有多少 token 经过 MoE 层，用来决定缓冲区要多大。
def cutedsl_moe_max_num_tokens() -> int:
    """Largest token count one forward routes through a CuteDSL MoE layer on one
    DP rank; sizes the standard-allgather wrapper, MegaMoE, and AR fusion buffers.

    Every input is a published leaf (``spec``, ``schedule``, ``exec.graph``), so
    this follows a post-publish override. Max over the prefill bound, the
    piecewise-prefill capture, and the decode/verify bound.
    """
    from sglang.srt.model_executor.cuda_graph_config import Backend

    # 投机解码的配置。
    spec = get_spec()
    # decode 时每条请求每步几个 token，不用投机解码就是 1。
    num_tokens_per_req = (
        (spec.speculative_num_draft_tokens or 1) if spec.speculative_algorithm else 1
    )
    # prefill 的上限。
    prefill_tokens = get_schedule().max_prefill_tokens
    # CUDA graph 的配置。
    cg_config = get_exec().graph.cuda_graph_config
    # prefill 用了分段录制的方式。
    if cg_config is not None and cg_config.prefill.backend == Backend.TC_PIECEWISE:
        # 和录制的最大长度比较，取较大的。
        prefill_tokens = max(prefill_tokens, cg_config.prefill.max_bs or 0)
    # decode 最多同时有多少条请求。
    decode_max_bs = (cg_config.decode.max_bs if cg_config is not None else 0) or 0
    # prefill 和 decode 中取较大的。
    return max(prefill_tokens, decode_max_bs * num_tokens_per_req)


# [略过] 【干什么】告诉外部的路由器：去哪里订阅"KV 缓存变化"的通知。
#        没有开启时返回 None。
# 路由器知道哪台机器缓存了什么，就能把请求发给命中率最高的那台。
def describe_kv_events_publisher(server_args: Any) -> Optional[dict]:
    """Return a structured description of this server's KV-event
    publisher, or `None` if publishing is disabled / misconfigured.

    This is the wire contract surfaced under the `kv_events` key on
    `/server_info` so KV-aware routers (e.g. sgl-router) can
    subscribe per-worker without operator-supplied port
    coordination. The router constructs the per-DP-rank SUB endpoint
    as tcp://<worker_host>:<endpoint_port_base + dp_rank> for
    every rank reported in dp_size.

    Returned descriptor shape:

        {
            "publisher": "zmq",
            "endpoint_host": "*",             # may be a ZMQ wildcard
                                              # ("*", "0.0.0.0", "::");
                                              # subscribers MUST substitute
                                              # the worker URL's host when
                                              # dialing
            "endpoint_port_base": 5557,       # base TCP port; per-rank
                                              # port = base + dp_rank
            "topic": "",                      # ZMQ topic prefix on the
                                              # SUB filter (empty =
                                              # subscribe-all)
            "block_size": <kv_event_block_size>,  # subscribers MUST
                                              # hash prompts at this size
            "dp_size": <dp_size>,             # number of SUB sockets to
                                              # open; not DCP-scaled, as
                                              # DCP shards within a rank
                                              # rather than adding
                                              # publishers
            "load_endpoint_port_base": <resolved>,
                                              # base TCP port of the load
                                              # range (load rank r = base
                                              # + r). Consumers MUST read
                                              # this key, not re-derive
                                              # it; present only when
                                              # --load-publish-endpoint
                                              # opted in and a range
                                              # resolved
            "load_topic": "load",             # SUB filter for the load
                                              # socket; present iff
                                              # load_endpoint_port_base
                                              # is present
            "replay_endpoint_port_base": 5558,
                                              # ROUTER replay port; rank r
                                              # = base + r, same host rule
                                              # as the SUB endpoints;
                                              # present only when
                                              # replay_endpoint is tcp
        }

    Returns None (i.e. "no publisher to describe") when any of:

    * --kv-events-config is unset / empty / malformed JSON,
    * the configured publisher is "null",
    * page_size is missing or non-positive (a placeholder
      block_size would cause silent KV-cache misses by hashing
      prompts at the wrong granularity on the router side),
    * the endpoint is not a routable TCP address (inproc:// /
      ipc://, missing port, non-integer port, port outside
      1..65535, or a bare unbracketed IPv6 host, which is
      ambiguous).

    NOTE for load-socket consumers: pair the load port with the worker's
    own URL host, as with the KV SUB endpoints — endpoint_host is a
    wildcard ("*", "0.0.0.0", "::") whenever the default packing applies,
    so splicing it yields tcp://*:PORT and connects to nothing.

    Reuses parse_advertisable_tcp and resolve_load_pub_range — the same
    helpers the scheduler binds through — so the advertisement cannot
    drift from the sockets.
    """
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import kv_event_block_size_of

    # Lazy import so loading server_args doesn't pull in
    # disaggregation / msgspec / zmq at module top level.
    from sglang.srt.disaggregation.kv_events import (
        LOAD_TOPIC,
        KVEventsConfig,
        parse_advertisable_tcp,
        resolve_load_pub_range,
    )

    # 只读地看配置。
    resolved = resolving_view(server_args)
    # 用户的通知配置。
    raw = resolved.kv_events_config
    # 每页多少个 token。
    page_size = resolved.page_size
    # 没配置，或者页大小无效。
    if not raw or page_size is None or page_size <= 0:
        # 没有开启。
        return None
    try:
        # 解析 JSON。
        cfg = KVEventsConfig.from_cli(raw)
    # 格式不对。
    except Exception:
        # 当作没有开启。
        # Malformed JSON / schema mismatch. The publisher would
        # have failed at server startup; /server_info must
        # keep working, so just report "no publisher" to consumers.
        return None
    # 明确关闭，或者没写地址。
    if cfg.publisher == "null" or not cfg.endpoint:
        # 没有开启。
        return None
    # 拆出主机名和端口。
    resolved_kv = parse_advertisable_tcp(cfg.endpoint)
    # 不是网络地址。
    if resolved_kv is None:
        # 外部没法订阅。
        return None
    # 主机名和端口。
    host, port = resolved_kv

    # 组装说明。
    descriptor = {
        # 发布方式。
        "publisher": cfg.publisher,
        # 主机名，可能是 "*"。
        "endpoint_host": host,
        # 起始端口，每份 DP 副本依次加 1。
        "endpoint_port_base": port,
        # 主题名。
        "topic": cfg.topic,
        # 每个缓存块多少个 token。
        "block_size": kv_event_block_size_of(resolved),
        # 有几份 DP 副本。
        # The wire key predates attention DP; it counts DP ranks.
        "dp_size": num_dp_ranks_of(resolved),
    }
    # 负载信息的端口。第二个返回值是失败原因，这里不需要。
    # Load range, from the same resolver SchedulerLoadPublisher binds
    # with (so the two can't drift). The decline reason is logged once at
    # startup, not here — this runs per /server_info request.
    resolved_range, _reason = resolve_load_pub_range(
        kv_endpoint=cfg.endpoint,
        replay_endpoint=cfg.replay_endpoint,
        dp_size=num_dp_ranks_of(resolved),
        load_publish_endpoint=resolved.load_publish_endpoint,
    )
    # 有。
    if resolved_range is not None:
        # 写入起始端口。
        descriptor["load_endpoint_port_base"] = resolved_range[1]
        # 写入主题名。
        descriptor["load_topic"] = LOAD_TOPIC
    # 重新发送历史通知的地址。
    resolved_replay = parse_advertisable_tcp(cfg.replay_endpoint)
    # 有。
    if resolved_replay is not None:
        # 写入起始端口。
        descriptor["replay_endpoint_port_base"] = resolved_replay[1]
    # 返回。
    return descriptor
