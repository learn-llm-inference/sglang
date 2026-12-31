# SGLang 源码阅读计划(推理引擎与调度方向)

> **写给谁**:读过 nano-vllm、准备读 SGLang 的引擎工程师。
> **读什么**:`python/sglang/srt/`,主线是引擎工程和调度,其余目录给出"读 / 选读 / 跳过"的建议。
> **对应版本**:`release/v1.0.0` 分支,commit `25b7220`。行号变得快,所以本文只写"文件 + 函数名"。

## 目录

- [第一部分:开始之前](#第一部分开始之前)
- [第二部分:分阶段阅读计划](#第二部分分阶段阅读计划)
- [第三部分:srt 目录全景](#第三部分srt-目录全景)
- [第四部分:源码注释准则](#第四部分源码注释准则)
- [附录](#附录)

---

# 第一部分:开始之前

## 1.1 怎么用这份文档

1. 先读完第一部分,脑子里有一张总图。
2. 按阶段 1 → 10 读核心主线,顺序不要跳。阶段 11 之后按工作需要选。
3. 每个阶段都是同一个节奏:**看图 → 按表读函数 → 写注释 → 答自测题 → 跑一个小实验**。
4. 写注释时照第四部分的准则来。注释写在自己的学习分支上。

文中的 `a/b.py::类.方法` 表示"`python/sglang/srt/a/b.py` 里的某个方法"。快速定位:

```bash
grep -n "def get_next_batch_to_run" python/sglang/srt/managers/scheduler.py
```

每个阶段标了"必读约 N 行",是用脚本统计的函数总行数(含注释、空行和可以跳过的特性分支;只统计表里写到具体函数或类的条目,整个文件的条目不计入),当作上限看。用阶段 1 测出你自己的速度,再去排后面的日程,比照抄别人的天数准。

## 1.2 先记住一句话

> **SGLang 和 nano-vllm 做的是同一件事:循环执行"选一批请求 → 跑一次模型 → 处理结果"。**
> 多出来的代码,绝大多数在回答三个问题:**怎么让 GPU 不等 CPU、怎么少算重复的前缀、显存不够时怎么办。**

读到任何看不懂的分支,先问它在回答这三个问题里的哪一个。如果都不是,它多半是某个可选特性(LoRA、多模态、Mamba、PD 分离……),第一遍直接跳过。

## 1.3 从 nano-vllm 到 SGLang:概念对照表

> nano-vllm 一侧是按它的常见版本凭记忆写的,没有逐行核对;你手里的版本可能略有不同(例如较新的版本已支持 chunked prefill)。

| 你在 nano-vllm 里认识的 | SGLang 里对应的 | 最重要的区别 |
|---|---|---|
| `LLM` / `LLMEngine` | `entrypoints/engine.py::Engine` | 引擎拆成多个进程,用 ZMQ 传消息 |
| 主进程里 tokenize | `managers/tokenizer_manager.py::TokenizerManager` | 独立的异步组件,与调度并行 |
| 主进程里 detokenize | `managers/detokenizer_manager.py::DetokenizerManager` | 独立进程,负责增量解码 |
| `Sequence` | `managers/schedule_batch.py::Req` | KV 相关的长度收在 `req.kv`(`managers/schedule_batch.py::ReqKvInfo`)里 |
| `list[Sequence]`(一批) | `managers/schedule_batch.py::ScheduleBatch` | 批是**长期存在的对象**,会合并、过滤、复制 |
| `Scheduler.schedule()` | `managers/scheduler.py::Scheduler.get_next_batch_to_run` | 同样是 prefill 优先,但准入时会预估未来的显存 |
| `Scheduler.postprocess()` | `managers/scheduler_components/batch_result_processor.py` | 默认(overlap)模式下,**下一批发出去之后**才处理上一批结果 |
| `preempt()` | `managers/schedule_batch.py::ScheduleBatch.retract_decode` | SGLang 叫 retract(撤回);"按优先级抢占"是另一回事 |
| `BlockManager` | KV 分配器 + 前缀缓存,两个独立的部件 | 见阶段 5、6 |
| 块哈希链做前缀缓存 | `mem_cache/unified_radix_cache.py::UnifiedRadixCache` | 基数树;默认 `page_size` 通常是 1,可以精确到单个 token |
| `seq.block_table` | `req_to_token[行号]` | 存的是**每个 token 的槽位**,不是块号 |
| `ref_count` | 树节点的 `lock_ref` | 锁一个节点会连它到根的整条路径一起锁 |
| `prepare_prefill` / `prepare_decode` | `ScheduleBatch.prepare_for_extend` / `prepare_for_decode` | 在调度侧做;之后再转成 `ForwardBatch` |
| `ModelRunner.run` | `managers/tp_worker.py::TpModelWorker` + `model_executor/model_runner.py::ModelRunner` | 分成两层 |
| `capture_cudagraph` | `model_executor/runner/decode_cuda_graph_runner.py::DecodeCudaGraphRunner` | prefill 也可以走图 |
| rank 0 用共享内存指挥其他 rank | **每张卡都有一个完整的 Scheduler** | 只广播请求,各卡自己算出相同的调度结果 |

几个词先对齐:SGLang 里 **extend = prefill**(在已有前缀后面"延伸"),**retract = 显存不足时把请求退回等待队列**,**fill ids = prompt + 已生成的 token**(撤回后重算时用得上)。

## 1.4 三个最容易带偏你的地方

1. **旧博客会误导你。** 这个版本里,实际服务用的缓存是 `UnifiedRadixCache`,不是大多数教程讲的 `RadixCache`;Scheduler 的很多职责也搬到了 `managers/scheduler_components/`。以你手上的代码为准。
2. **默认跑的不是 `event_loop_normal`。** 默认开启 overlap,跑的是 `event_loop_overlap`。但请先读 normal:两者的零件一样,normal 没有"结果晚一步到"的干扰。
3. **文件巨大,但主线很细。** `managers/scheduler.py` 有七千多行,主循环只有三十行左右。不要从第一行往下读。

## 1.5 总图:进程与数据流

```mermaid
flowchart LR
    U[用户 / HTTP] --> TM

    subgraph P0[主进程]
        TM[TokenizerManager<br/>文本变 token id<br/>等待并返回结果]
    end

    subgraph P1[Scheduler 进程 · 每张卡一个]
        direction TB
        S[Scheduler<br/>决定这一步跑谁] --> W[TpModelWorker<br/>ModelRunner<br/>前向 + 采样]
        W --> S
        S <--> M[(KV 池 + 基数树)]
    end

    subgraph P2[Detokenizer 进程]
        D[DetokenizerManager<br/>token id 变文本]
    end

    TM -- 分词后的请求 --> S
    S -- 新 token id --> D
    D -- 增量文本 --> TM
    TM --> U
```

为什么要拆进程?Python 有 GIL。分词和解码都吃 CPU,放在同一个进程里会拖慢调度循环;调度慢了,GPU 就空转。

## 1.6 总图:一个请求的一生

```mermaid
stateDiagram-v2
    [*] --> WAITING: 收到请求
    WAITING --> CHUNKED: prompt 太长,先算一段
    CHUNKED --> CHUNKED: 继续算下一段
    CHUNKED --> PREFILL_LAUNCHED: 最后一段已发出
    WAITING --> PREFILL_LAUNCHED: prefill 已发出
    PREFILL_LAUNCHED --> DECODING: 并入 running_batch
    PREFILL_LAUNCHED --> [*]: 第一个 token 就结束
    DECODING --> DECODING: 每步生成一个 token
    DECODING --> WAITING: 撤回或被抢占
    DECODING --> [*]: 遇到 EOS 或到达长度上限
```

这些状态名就是 `managers/scheduler_components/request_list.py::ListKind` 里的名字。规则是:**一个活着的请求,同一时刻最多在一个列表里**。排查"请求丢了""KV 没释放"时,先查它在哪个列表。

## 1.7 准备工作

- 建学习分支,不要在开发分支上写学习注释:

  ```bash
  git switch -c study/srt-notes
  ```

- 编辑器装好"跳转到定义"和"查找引用",这两个功能会比全文搜索用得多。
- 有 GPU 时,用一个小模型,先关掉几个会增加干扰的特性,得到最接近 nano-vllm 的运行方式:

  ```bash
  python3 -m sglang.launch_server --model-path Qwen/Qwen3-0.6B --disable-overlap-schedule --disable-radix-cache --disable-decode-cuda-graph --disable-prefill-cuda-graph
  ```

  读到对应阶段时,再逐个把特性打开,观察区别。
- 没有 GPU 也能读完核心部分。本文配套的单元测试多数在仓库里登记为 CPU 测试(`register_cpu_ci`),装好 `python/` 依赖就能尝试运行。仓库还有一个用延迟预测代替真实前向的模拟器,见 `docs/docs/advanced_features/sglang_simulator.mdx`。

---

# 第二部分:分阶段阅读计划

```mermaid
flowchart TD
    A[1 进程与请求链路] --> B[2 普通调度循环]
    B --> C[3 Req 与 ScheduleBatch]
    C --> D[4 排序与准入]
    D --> E[5 KV 显存管理]
    E --> F[6 前缀缓存]
    F --> G[7 模型执行]
    G --> H[8 结果处理]
    H --> I[9 分块 · 撤回 · 抢占]
    I --> J[10 Overlap 调度]
    J --> K[11 多卡:TP · PP · DP]
    J --> L[12 PD 分离]
    J --> M[13 HiCache]
    J --> N[14 投机解码 · 结构化输出]
```

1–10 是核心主线,11–14 互相独立,可任选。

---

## 阶段 1:进程怎么启动,请求怎么流动

> 配套教程（Jupyter 笔记本，含讲解、练习和模拟运行）：[SGLANG_STAGE1_GUIDE](SGLANG_STAGE1_GUIDE/README.md)

**目标**:能说清一个 HTTP 请求经过哪些进程、每一跳传的是什么对象。

**必读约 680 行**

### 看图

```mermaid
sequenceDiagram
    participant H as HTTP / Engine
    participant T as TokenizerManager
    participant S as Scheduler(rank 0)
    participant O as 其他 rank 的 Scheduler
    participant D as Detokenizer

    H->>T: GenerateReqInput(文本)
    T->>T: 分词,登记 ReqState
    T->>S: TokenizedGenerateReqInput(token id)
    S->>O: 广播请求
    Note over S,O: 每张卡各自调度,结果必须一致
    loop 每生成一些 token
        S->>D: BatchTokenIDOutput
        D->>T: BatchStrOutput
        T->>T: 按 rid 找到 ReqState,唤醒协程
        T-->>H: 流式返回
    end
```

### 按这个顺序读

| 顺序 | 函数 | 带着什么问题读 |
|---|---|---|
| 1 | `entrypoints/engine.py::Engine._launch_subprocesses` | 启动了哪几类进程?先后顺序? |
| 2 | `entrypoints/engine.py::Engine._launch_scheduler_processes` | 几张卡、几个进程?(`pp_rank × tp_rank`) |
| 3 | `managers/scheduler.py::run_scheduler_process` | 子进程入口:建 Scheduler → 报告就绪 → 进循环 |
| 4 | `managers/scheduler.py::_dispatch_event_loop_once` | 共有几种循环?默认进哪个? |
| 5 | `managers/tokenizer_manager.py::TokenizerManager.generate_request` | 请求如何发出、结果如何等回来 |
| 6 | `managers/tokenizer_manager.py::TokenizerManager._send_one_request` | 真正发送的地方 |
| 7 | `managers/scheduler_components/request_receiver.py::SchedulerRequestReceiver.recv_requests` | 非阻塞收取,再广播给其他卡 |
| 8 | `managers/detokenizer_manager.py::DetokenizerManager.event_loop` | 收 id、解码、发文本 |
| 9 | `managers/tokenizer_manager.py::TokenizerManager.handle_loop` | 结果回到主进程后如何分发 |

`managers/io_struct.py` 当字典查,只需认识 `GenerateReqInput`、`TokenizedGenerateReqInput`、`BatchTokenIDOutput`、`BatchStrOutput`、`AbortReq`。

**第一遍跳过**:HTTP 路由细节、OpenAI 协议适配、多模态处理、Rust 相关分支。

### 顺带认识配置系统

你会到处看到 `get_schedule()`、`get_memory()`、`get_parallel()`。它们返回按主题分组的**最终配置**:

```text
命令行参数 → ServerArgs(用户原始输入)→ arg_groups 里的 hook 补默认值
          → publish()→ 各模块用 get_xxx() 读取
```

所以想知道某个参数的真实默认值,不能只看字段声明。例如 `chunked_prefill_size` 声明为空,实际值由 `arg_groups/memory_hook.py` 按显存大小决定。读 `runtime_context.py::publish` 知道有这回事即可。

### 容易误解

- **不是** rank 0 调度完再告诉其他卡。请求广播后,每张卡都独立运行一遍调度。所以调度代码里不能出现随机数、本地时间比较之类会让各卡结果不同的东西,否则多卡通信会卡死。
- 增量解码不能一个 token 一个 token 地解:一个汉字可能由几个 token 拼成。对照 `managers/detokenizer_manager.py::DetokenizerManager._decode_batch_token_id_output` 看它怎么处理半个字符。

### 自测

1. TokenizerManager 同时等着几百个请求,结果回来时怎么知道该唤醒谁?
2. 为什么收请求要用非阻塞方式?

<details><summary>参考答案</summary>

1. 每个请求有唯一的 `rid`,`rid → ReqState` 存在字典里,`ReqState` 里有用来唤醒协程的事件。
2. 循环里还有正在 decode 的请求。如果阻塞等新请求,GPU 就停了。
</details>

**小实验**:在上表 5、7、8、9 四处各加一行打印 `rid` 和时间戳,发一个请求,把输出顺序和时序图对照。

---

## 阶段 2:最核心的循环(先读 normal 版)

**目标**:闭上眼能画出一次循环;知道 SGLang 如何在 prefill 和 decode 之间选择。

**必读约 400 行**

### 看图:一次循环

```mermaid
flowchart TD
    A[ingest_requests<br/>收新请求,放进 waiting_queue] --> P{引擎暂停?}
    P -- 是 --> A
    P -- 否 --> B[get_next_batch_to_run<br/>决定跑哪一批]
    B --> C{有批次?}
    C -- 有 --> D[run_batch<br/>前向 + 采样]
    D --> E[process_batch_result<br/>追加 token,判断结束]
    C -- 没有 --> F[on_idle<br/>空闲自检]
    E --> G[last_batch = batch]
    F --> G
    G --> A
```

### 看图:这一步跑 prefill 还是 decode

```mermaid
flowchart TD
    S[开始] --> M{上一批是 prefill?}
    M -- 是 --> M1[去掉没算完的分块请求<br/>其余并入 running_batch]
    M -- 否 --> N
    M1 --> N[过滤掉已结束的请求]
    N --> Q[尝试从 waiting_queue<br/>组一个新的 prefill 批]
    Q --> R{组出来了?}
    R -- 是 --> X[跑 prefill]
    R -- 否 --> Y{running_batch 有请求?}
    Y -- 有 --> Z[update_running_batch<br/>检查显存,准备 decode]
    Y -- 没有 --> I[空闲]
```

### 三个"批"的关系

这是第一个真正的难点。nano-vllm 只有 `waiting` 和 `running` 两个队列,SGLang 多了"批对象":

| 变量 | 含义 |
|---|---|
| `running_batch` | 所有正在 decode 的请求组成的长期批次 |
| `last_batch` | **上一步**跑的批次。如果是 prefill,里面的请求还没进 `running_batch` |
| `batch` / `cur_batch` | **这一步**要跑的批次 |

用一个例子走一遍。A、B 先到,C 后到:

```text
步  waiting   跑什么          这一步开始时 last_batch   合并后的 running_batch
1   [A,B]     prefill{A,B}    空                        {}
2   [C]       prefill{C}      prefill{A,B}              {A,B}     ← 先合并,再发现 C 可以 prefill
3   []        decode{A,B,C}   prefill{C}                {A,B,C}
4   []        decode{A,B,C}   decode{A,B,C}             {A,B,C}
```

第 2 步能看出 prefill 优先的代价:A、B 本可以 decode,却要等 C。这就是新请求不断到来时,老请求出字变卡的原因。

### 按这个顺序读

| 顺序 | 函数 | 带着什么问题读 |
|---|---|---|
| 1 | `managers/scheduler.py::Scheduler.event_loop_normal` | 和 nano-vllm 的 `step()` 逐行对照 |
| 2 | `managers/scheduler.py::Scheduler.ingest_requests` | 消息从 socket 到处理函数 |
| 3 | `managers/scheduler.py::Scheduler._add_request_to_queue` | 请求何时真正进入 `waiting_queue` |
| 4 | `managers/scheduler.py::Scheduler.get_next_batch_to_run` | 对着上面第二张图读 |
| 5 | `managers/scheduler.py::Scheduler.update_running_batch` | 只看"显存够"的路径,撤回留到阶段 9 |
| 6 | `managers/scheduler.py::Scheduler.process_batch_result` | 只看它如何分流到 prefill / decode |

**第一遍跳过**(都在 `get_next_batch_to_run` 里):`dllm_config`、`enable_hisparse`、`need_mlp_sync`、`ngram_embedding_manager`、`_process_hicache_events`。把它们用注释标成"可选特性,略过",剩下的骨架很短。

`Scheduler.__init__` 只是依次调用一串 `init_*`,扫一眼名字即可。

### 自测

1. prefill 批跑完后,里面的请求在哪一行进入 `running_batch`?是这一步还是下一步?
2. `batch_is_full` 是干什么用的?什么时候清掉?

<details><summary>参考答案</summary>

1. 下一步。`get_next_batch_to_run` 开头发现 `last_batch` 是 extend,才 `merge_batch`。
2. 它记住"上次已经试过,装不下更多请求",避免每一步都白跑一遍准入逻辑。只要有请求离开、腾出了空间,就重置为 False。
</details>

**配套测试**:`test/registered/unit/managers/test_scheduler_running_reqs.py`

---

## 阶段 3:两个核心数据结构 Req 和 ScheduleBatch

**目标**:看到任何一个长度字段都能说出它指哪一段;知道批的张量是怎么来的。

**必读约 890 行**

### 看图:三种"批",三种用途

```mermaid
flowchart LR
    R[Req<br/>单个请求的全部状态<br/>活得最久] --> SB[ScheduleBatch<br/>调度用<br/>请求列表 + 张量<br/>会合并和过滤]
    SB --> FB[ForwardBatch<br/>模型前向用<br/>只有张量和元数据<br/>用一次就丢]
```

### 看图:Req 的各种长度

假设 prompt 有 8 个 token,前 3 个命中缓存,这一步把剩下的全部算完:

```text
token position    0   1   2   3   4   5   6   7
                  |--cached--|------to run------|
                             ^                  ^
                      prefix_len = 3      extend_end = 8

extend_len = extend_end - prefix_len = 5   ← 这一步真正送进模型的 token 数
```

`req.kv` 里还有四个长度,描述 KV 归谁管:

```text
0         cache_protected_len     kv_committed_len     kv_allocated_len
|------ A ---------|--------- B ---------|--------- C --------|

A:归前缀树所有,请求无权释放
B:归请求自己所有,请求结束时插入树或释放
C:已分配、还没提交,投机解码时才常见
```

跟着同一个请求走一遍(`page_size = 1`,普通解码):

| 时刻 | `cache_protected_len` | `kv_committed_len` | `kv_allocated_len` | `output_ids` |
|---|---|---|---|---|
| 匹配到 3 个前缀 | 3 | 0 | 0 | `[]` |
| 为 prefill 分配完 | 3 | 8 | 8 | `[]` |
| prefill 结果处理完 | 8(prompt 已插入树) | 8 | 8 | `[a]` |
| 准备第一次 decode | 8 | 9 | 9 | `[a]` |
| decode 结果处理完 | 8 | 9 | 9 | `[a, b]` |

注意两点:

- 普通解码在**分配时**就把 `kv_committed_len` 加一,不等前向算完。
- 最后生成的那个 token 还没送进模型,所以它没有 KV:**已有 KV 的长度 = prompt 长度 + 输出长度 − 1**。

### 按这个顺序读

| 顺序 | 函数 | 带着什么问题读 |
|---|---|---|
| 1 | `managers/schedule_batch.py::ReqKvInfo` | 对着上面的图认字段 |
| 2 | `managers/schedule_batch.py::Req.init_next_round_input` | 每次准备 prefill 前做什么 |
| 3 | `managers/schedule_batch.py::Req._compute_max_prefix_len` | 为什么最多只匹配到 `长度 − 1` |
| 4 | `managers/schedule_batch.py::Req.update_finish_state` | 结束条件的检查顺序 |
| 5 | `managers/schedule_batch.py::ScheduleBatch.init_new` | 批如何创建 |
| 6 | `managers/schedule_batch.py::ScheduleBatch.prepare_for_extend` | 只看 `input_ids`、`seq_lens`、分配这几段 |
| 7 | `managers/schedule_batch.py::ScheduleBatch.prepare_for_decode` | decode 每步改了哪些张量 |
| 8 | `managers/schedule_batch.py::ScheduleBatch.filter_batch` | 请求走了,张量怎么缩 |
| 9 | `managers/schedule_batch.py::ScheduleBatch.merge_batch` | 请求来了,张量怎么拼 |

`Req.__init__` 字段极多,不要背。写注释时按"身份 / 输入输出 / KV / 采样 / 结束状态 / 特性专用"分组即可。

### prefill 的输入是"拼平"的

nano-vllm 也是这样做的,所以应该眼熟。两个请求拼成一维,没有 padding:

```text
请求 A 要算 [11, 12, 13],请求 B 要算 [21, 22]

input_ids  = [11, 12, 13, 21, 22]   形状 [这一步的总 token 数]
seq_lens   = [3, 2]                 形状 [请求数](这里前缀都为 0)
```

decode 时每个请求只有一个 token,`input_ids` 的形状就是 `[请求数]`。

### 自测

1. 一个 prompt 完全命中缓存,为什么还要重新算最后一个 token?
2. `prepare_for_decode` 写的是 `self.seq_lens = self.seq_lens + 1`,为什么不用 `+= 1`?

<details><summary>参考答案</summary>

1. 采样需要最后一个位置的 logits,而缓存只存 K 和 V,不存 logits。
2. `+=` 会原地修改张量。overlap 模式下,上一步的前向可能还在 GPU 上读它;建一个新张量就不会互相影响。
</details>

**配套测试**:`test/registered/unit/managers/test_req_kv_lengths.py`、`test/registered/unit/managers/test_req_finish_state.py`、`test/registered/unit/managers/test_schedule_batch_prepare_for_decode.py`

---

## 阶段 4:谁先跑、能跑几个(排序与准入)

**目标**:看到一个请求迟迟不被调度,能说出它卡在哪一关。这是调度方向最重要的一章。

**必读约 1330 行**

### 看图:组一个 prefill 批

```mermaid
flowchart TD
    A[_get_new_batch_prefill_raw] --> B{队列空或 batch_is_full<br/>且没有未完成的分块?}
    B -- 是 --> Z[不做 prefill]
    B -- 否 --> C[按策略给 waiting_queue 排序]
    C --> D[建 PrefillAdder,填好各项预算]
    D --> E{有未完成的分块请求?}
    E -- 有 --> E1[先放它的下一段]
    E -- 无 --> F
    E1 --> F[按顺序取下一个等待请求]
    F --> G[匹配前缀缓存]
    G --> H[add_one_req:预算够吗?]
    H -- CONTINUE --> F
    H -- NO_TOKEN 显存不够 --> I[batch_is_full = True,停]
    H -- OTHER 本步计算量用完 --> J[停]
    I --> K[把选中的请求组成 ScheduleBatch]
    J --> K
```

`_get_new_batch_prefill_raw` 里最后若一个请求都没选中,同样是"不做 prefill"。

### 第一关:排序

| 策略 | 做法 | 适合 |
|---|---|---|
| `fcfs`(默认) | 先来先服务 | 通用 |
| `lpm` | 命中前缀最长的先跑 | 大量请求共享前缀 |
| `dfs-weight` | 按基数树的深度优先顺序,让同一分支的请求挨在一起 | 同上 |
| `lof` | 预计输出最长的先跑 | 离线批处理 |
| `random` | 随机 | 对照实验 |

还有 `hrrn`、`shortest-prefill-first`、`routing-key`,用到再看。等待队列超过 `WAITING_QUEUE_PREFIX_MATCH_MAX`(128)时,`lpm` 会改用更便宜的做法(退回 `fcfs`,或只给队首一小段排序),因为逐个匹配前缀本身很耗 CPU。

### 第二关:预算

`PrefillAdder` 就像往车上装货,同时受几条限制:

| 限制 | 含义 | 用完时返回 |
|---|---|---|
| `remaining_total` | 显存:**算上所有请求未来要生成的 token** | `NO_TOKEN` |
| `remaining_current` | 显存:只算眼下要占的 | `NO_TOKEN` |
| `rem_input_tokens` | 本步输入 token 总量(`max_prefill_tokens`) | `OTHER` |
| `rem_chunk_tokens` | 本步分块大小(`chunked_prefill_size`) | `OTHER` |

nano-vllm 只问"现在的块够不够这次 prefill"。SGLang 多问一句:**"将来大家一起变长,够不够?"**

### 用数字算一遍

设 `page_size = 1`,忽略各种小额预留:

```text
可用 = 空闲 300 + 可淘汰的缓存 500                        = 800
正在跑 R1:max_new=200,已生成 50,剩 150 × ratio 0.5     =  75
正在跑 R2:max_new=100,已生成 20,剩  80 × ratio 0.5     =  40
remaining_total = 800 - 75 - 40                          = 685

新请求 N:prompt 500,命中前缀 100,max_new 128
  N 命中的 100 个 token 不能再被淘汰,先锁住 → 685 - 100  = 585
  N 需要 (500 - 100) + 128                               = 528
  528 < 585 → 准入
```

`new_token_ratio` 是一个经验系数:多数请求在 `max_new_tokens` 之前就遇到 EOS,所以只按一部分预留。它一直在自我调节:

```mermaid
flowchart LR
    A[初始 0.7] -- 每次正常 decode<br/>稍微降低 --> B[更激进<br/>允许更多请求]
    B -- 发生撤回<br/>重新估算 --> A2[更保守]
    A2 -- 继续降低 --> B
```

还有两个细节:正在跑的请求按比例折算,而**新请求自己按完整的 `max_new_tokens` 计算**(两者都封顶 4096);设置了 `ignore_eos` 的请求一定会生成到头,比例取 1。

### 按这个顺序读

| 顺序 | 函数 | 带着什么问题读 |
|---|---|---|
| 1 | `managers/scheduler.py::Scheduler._get_new_batch_prefill_raw` | 对着流程图,先找到主干 |
| 2 | `managers/schedule_policy.py::SchedulePolicy.calc_priority` | 排序入口 |
| 3 | `managers/schedule_policy.py::SchedulePolicy._determine_active_policy` | 什么时候降级 |
| 4 | `managers/schedule_policy.py::PrefillAdder.__init__` | 预算的初始值从哪来 |
| 5 | `managers/schedule_policy.py::PrefillAdder.add_one_req` | 准入主流程,`needs_host_load_back` 整段跳过 |
| 6 | `managers/schedule_policy.py::PrefillAdder._select_prefill_admission` | 整个放下,还是切一段? |
| 7 | `managers/schedule_policy.py::PrefillAdder._commit_prefill_admission` | 准入后记了哪些账 |
| 8 | `managers/schedule_policy.py::PrefillAdder.budget_state` | 返回值怎么决定 |
| 9 | `mem_cache/prefill_budget.py::PrefillBudget` | 只读这个基类,子类是 SWA / 统一内存专用 |
| 10 | `managers/scheduler_components/new_token_ratio_tracker.py::NewTokenRatioTracker` | 很短,全读 |

### 容易误解

- `NO_TOKEN` 和 `OTHER` 差别很大。前者说"显存不够,下一步再试也没用",所以设 `batch_is_full`;后者只说"这一步够了",下一步继续装。
- 第 5 步里 `_lock_node` 是临时锁:判断期间保护命中的前缀。真正长期的锁在 `_commit_prefill_admission` 里加。

### 自测

1. 把 `ratio` 固定成 1 会怎样?固定成 0 呢?
2. 为什么可淘汰的缓存能算进可用显存?

<details><summary>参考答案</summary>

1. 固定为 1:几乎不会撤回,但同时跑的请求少,显存浪费。固定为 0:塞进很多请求,decode 时频繁撤回、反复重算。
2. 没有请求引用的缓存只是"留着备用",需要时可以随时删掉。
</details>

**配套测试**:`test/registered/unit/managers/test_schedule_policy.py`、`test/registered/unit/managers/test_prefill_adder.py`、`test/registered/unit/mem_cache/test_prefill_memory_budget.py`

**小实验**:仿照 `test_prefill_adder.py`,把上面的数字例子写成一个测试。

---

## 阶段 5:KV 显存怎么管

**目标**:给一个请求和一个 token 位置,能一步步找到它的 K、V 在显存哪里。

**必读约 620 行**

### 看图:两级查表

```mermaid
flowchart LR
    A["Req<br/>req_pool_idx = 7"] --> B["req_to_token[7]<br/>一行,按 token 位置排列"]
    B -- "位置 3 → 槽位 42" --> C["k_buffer[层][42]<br/>v_buffer[层][42]"]
    P[分配器<br/>哪些槽位空闲] -. 发放槽位 .-> B
```

用具体数字看,两个请求共享前缀 `[1, 2, 3]`:

```text
req_to_token(每行一个请求,每列一个 token 位置)

position      0    1    2    3    4
row 0      [  0,   0,   0,   0,   0 ]   ← 占位行,给 CUDA graph 补齐用
row 7 (A)  [ 40,  41,  42,  50,  51 ]
row 8 (B)  [ 40,  41,  42,  60,   - ]
              \_________/
              前缀共享 = 两行写着相同的槽位号,不拷贝 KV
```

### 和 nano-vllm 的 BlockManager 对比

nano-vllm 的 `BlockManager` 一个类管三件事,SGLang 把它们拆开:

| 职责 | nano-vllm | SGLang |
|---|---|---|
| 谁占了哪些位置 | `seq.block_table` | `mem_cache/memory_pool.py::ReqToTokenPool` |
| 哪些位置空闲 | `free_block_ids` | `mem_cache/allocator/token.py` 或 `mem_cache/allocator/paged.py` |
| 哪些内容能复用 | `hash_to_block_id` | 前缀缓存(阶段 6) |
| 真正的 KV 张量 | `ModelRunner.kv_cache` | `mem_cache/memory_pool.py::MHATokenToKVPool` 等 |

### page_size 是什么

分配的最小单位。多数平台默认是 1,每个 token 单独分配;为 64 时,64 个连续位置一起分配。

```text
page_size = 4,请求已有 6 个 token:

page 5 [t0 t1 t2 t3]    page 9 [t4 t5 __ __]
                                      ^^ ^^ 接下来 2 次 decode 不用申请新页
```

所以判断"下一步 decode 要不要新页"只看一件事:`kv_committed_len % page_size == 0`,见 `ScheduleBatch.new_tokens_required_next_decode`。

### 按这个顺序读

| 顺序 | 函数 | 带着什么问题读 |
|---|---|---|
| 1 | `mem_cache/memory_pool.py::ReqToTokenPool` | 先读 `__init__`、`alloc`、`free` |
| 2 | `mem_cache/allocator/token.py::TokenToKVPoolAllocator` | `page_size = 1` 的版本,最简单 |
| 3 | `mem_cache/allocator/paged.py::PagedTokenToKVPoolAllocator.alloc` | 页号怎么变成槽位号 |
| 4 | `mem_cache/allocator/paged.py::PagedTokenToKVPoolAllocator.alloc_decode` | 当前页没满就不拿新页 |
| 5 | `mem_cache/allocator/paged.py::PagedTokenToKVPoolAllocator.free` | 为什么有时先攒着再释放 |
| 6 | `mem_cache/allocation.py::alloc_for_extend` | 只看 `page_size = 1` 的分支 |
| 7 | `mem_cache/allocation.py::alloc_for_decode` | 同上 |
| 8 | `mem_cache/common.py::release_kv_cache` | 请求结束时 KV 去了哪 |
| 9 | `mem_cache/memory_pool.py::MHATokenToKVPool._create_buffers_normal` | 只看 KV 张量的形状:`[槽位数, 头数, 每头维度]` |

**第一遍跳过**:`mem_cache/kv_cache_configurator.py`(计算池子开多大,四千多行)、Mamba / SWA / DeepSeek 专用池、统一内存(unified memory)相关。

### 自测

1. 为什么第 0 行和第 0 个槽位要留空?
2. 分配失败时,在什么地方去淘汰缓存?

<details><summary>参考答案</summary>

1. CUDA graph 的批大小固定,不足时用假请求补齐。假请求的行号默认是 0,读写都落在占位处,不会弄坏真实数据。
2. 分配之前,由 `mem_cache/common.py::evict_from_tree_cache` 一类的函数让前缀缓存先腾出空间,分配器自己不懂缓存。
</details>

**配套测试**:`test/registered/unit/mem_cache/test_paged_allocator_lazy_release.py`、`test/registered/unit/mem_cache/test_paged_free_segment.py`

---

## 阶段 6:前缀缓存(RadixAttention)

**目标**:能手画一棵基数树的匹配、分裂、插入、淘汰;知道生产代码比教学版多了什么。

**必读约 510 行**

### 先读哪个文件

| 文件 | 用途 |
|---|---|
| `mem_cache/radix_cache.py` | **先读它**。八百行,概念完整。在当前版本里主要用于等待队列内部的模拟匹配 |
| `mem_cache/unified_radix_cache.py` | 实际服务用的控制器,负责真正分配和释放 |
| `mem_cache/unified_cache/unified_tree_core.py` | 实际服务用的树,只做决定 |

默认选哪个,看 `mem_cache/registry.py::default_radix_cache_factory`。

### 看图:插入与分裂

先插入 `[1,2,3,4,5]`,再插入 `[1,2,3,8,9]`:

```mermaid
flowchart LR
    subgraph 之前
        R1((根)) --> N1["[1,2,3,4,5]"]
    end
    subgraph 之后
        R2((根)) --> N2["[1,2,3]<br/>公共前缀"]
        N2 --> N3["[4,5]"]
        N2 --> N4["[8,9]"]
    end
    N1 ==> R2
```

每个节点存一段 token(key)和这些 token 对应的 KV 槽位号(value)。**分裂只是切开两个数组,不移动 KV 数据。**

### 和哈希链对比

| | nano-vllm 哈希链 | 基数树 |
|---|---|---|
| 匹配粒度 | 整块(例如 256) | `page_size`,默认多为 1 |
| 查找 | 逐块算哈希、查字典 | 从根往下走 |
| 淘汰 | 块被重新分配时才失效 | 从叶子开始,按策略(默认 LRU)淘汰 |
| 引用保护 | 每块 `ref_count` | 锁节点时,到根的路径全部加锁 |

为什么只从叶子淘汰?子节点的 KV 必须接在父节点后面才有意义,先删父节点,子节点就成了孤儿。

### 看图:KV 所有权的流转

```mermaid
flowchart TD
    A[请求匹配前缀] --> B[锁住命中的节点<br/>防止被淘汰]
    B --> C[为剩余部分分配新槽位<br/>归请求所有]
    C --> D[prefill 完成<br/>checkpoint:prompt 部分插入树]
    D --> E[decode:新槽位归请求所有]
    E --> F{怎么离开?}
    F -- 正常结束 --> G[checkpoint:把输出也插入树<br/>解锁,变成可淘汰]
    F -- 被撤回 --> H[不插入,直接释放自己的部分<br/>解锁]
```

两个请求同时算了同一段前缀怎么办?后插入的那个会发现树里已经有了,于是释放自己的重复槽位,改用树里的。所以 checkpoint 之后要重写 `req_to_token` 里的那一段。

### 按这个顺序读

| 顺序 | 函数 | 带着什么问题读 |
|---|---|---|
| 1 | `mem_cache/radix_cache.py::TreeNode` | 节点里有什么 |
| 2 | `mem_cache/radix_cache.py::RadixCache.match_prefix` | 文档字符串写得很好 |
| 3 | `mem_cache/radix_cache.py::RadixCache._match_prefix_helper` | 往下走的过程 |
| 4 | `mem_cache/radix_cache.py::RadixCache._split_node` | 对着图逐行读 |
| 5 | `mem_cache/radix_cache.py::RadixCache._insert_helper` | 边走边分裂 |
| 6 | `mem_cache/radix_cache.py::RadixCache.inc_lock_ref` | 为什么一直走到根 |
| 7 | `mem_cache/radix_cache.py::RadixCache.evict` | 叶子删掉后,父节点可能变成新的叶子 |
| 8 | `mem_cache/unified_cache/components/README.md` | 切换到生产版本前先看这份设计说明 |
| 9 | `mem_cache/unified_radix_cache.py::UnifiedRadixCache.match_prefix` | 和教学版对照 |
| 10 | `mem_cache/unified_radix_cache.py::UnifiedRadixCache._checkpoint_into_tree` | 找到"插入 → 改写行 → 解锁旧节点 → 锁新节点"四步 |
| 11 | `mem_cache/unified_cache/unified_tree_core.py::UnifiedTreeCore._match_prefix_helper` | 多了"每个组件都同意才算命中" |

### 生产版多了什么

一句话:**树负责决定,缓存负责执行**。`UnifiedTreeCore` 不碰显存,只返回一串动作(例如"释放这些槽位"),由 `UnifiedRadixCache` 去执行。再加上可插拔的组件:普通注意力(FULL)、滑动窗口(SWA)、Mamba 状态。只关心普通模型时,眼里只看 FULL 就够了。

### 自测

1. LoRA A 和 LoRA B 收到完全相同的 prompt,能共享 KV 吗?代码靠什么区分?
2. 一个节点 `lock_ref = 0` 但有子节点,能立刻淘汰吗?

<details><summary>参考答案</summary>

1. 不能,权重不同,KV 就不同。`RadixKey` 带 `extra_key`,它不同就不会匹配到一起。
2. 不能,得先淘汰它的子节点。
</details>

**配套测试**:`test/registered/unit/mem_cache/test_radix_cache_unit.py`(仓库把它登记为 GPU 测试)

**小实验**:用 `RadixCache.create_simulated()` 建树(参考 `test_schedule_policy.py`),插入上面的两个序列并打印树,先手画再对答案。

---

## 阶段 7:模型怎么跑起来

**目标**:从 `ScheduleBatch` 一路跟到注意力算子,再到采样出 token。

**必读约 1590 行**

### 看图

```mermaid
flowchart TD
    A[Scheduler.run_batch] --> B[TpModelWorker.forward_batch_generation]
    B --> C[ForwardBatch.init_new<br/>整理成模型要的张量]
    C --> D[ModelRunner.forward]
    D --> E{能走哪条路?}
    E -- decode 且批大小合适 --> F[DecodeCudaGraphRunner<br/>重放录好的图]
    E -- prefill 且条件满足 --> G[PrefillCudaGraphRunner]
    E -- 其他 --> H[EagerRunner<br/>普通 PyTorch 执行]
    F --> I[LlamaForCausalLM.forward]
    G --> I
    H --> I
    I --> J[RadixAttention.forward]
    J --> K[注意力后端<br/>FlashInfer / Triton / ...]
    I --> L[LogitsProcessor]
    L --> M[ModelRunner.sample<br/>得到 next_token_ids]
```

严格说,走图时不会再执行 Python 的 `forward`,图里是启动时录下来的 GPU 操作;箭头表示"计算内容相同"。

### 为什么要 CUDA graph

decode 每步计算量小,Python 逐个发起 GPU 操作的开销就显得很大。把一串操作录下来,以后一次性重放。代价是**形状和内存地址必须固定**:

```text
录制过的批大小:1, 2, 4, 8, 12, 16 ...(示意)
实际 5 个请求 → 选 8 的图 → 补 3 个假请求
              → 把真实数据拷进固定的缓冲区 → 重放 → 只取前 5 行
```

这和 nano-vllm 的 `capture_cudagraph` 是同一个思路。

### RadixAttention 不是一种新的注意力

`layers/radix_attention.py` 里的 `RadixAttention` 只是一个**转接口**:它把 q、k、v 和 `ForwardBatch` 交给当前选定的注意力后端。真正写 KV、做计算的是 `layers/attention/` 下的后端。后端用 `req_to_token` 查出每个请求的槽位,于是不同请求能读到同一份前缀 KV。

### 按这个顺序读

| 顺序 | 函数 | 带着什么问题读 |
|---|---|---|
| 1 | `managers/scheduler.py::Scheduler.run_batch` | 先只看 overlap 关闭、非投机的 `else` 分支 |
| 2 | `managers/tp_worker.py::TpModelWorker.forward_batch_generation` | 前向和采样的分界线 |
| 3 | `model_executor/forward_mode.py::ForwardMode` | 有哪些模式,`is_extend` 包含谁 |
| 4 | `model_executor/forward_batch_info.py::ForwardBatch.init_new` | `positions` 怎么来 |
| 5 | `model_executor/model_runner.py::ModelRunner._forward_raw` | 三选一 |
| 6 | `model_executor/runner/eager_runner.py::EagerRunner.execute` | 最直白的一条路 |
| 7 | `models/llama.py::LlamaForCausalLM.forward` | 和 nano-vllm 的模型对照 |
| 8 | `models/llama.py::LlamaAttention.forward` | 注意它不关心 KV 在哪 |
| 9 | `layers/radix_attention.py::RadixAttention.forward` | 只看最后的 `get_attn_backend().forward` |
| 10 | `model_executor/runner/decode_cuda_graph_runner.py::DecodeCudaGraphRunner.can_run_graph` | 什么时候不能走图 |
| 11 | `model_executor/runner/decode_cuda_graph_runner.py::DecodeCudaGraphRunner.execute` | 拷入 → 重放 → 截取 |
| 12 | `model_executor/model_runner.py::ModelRunner.sample` | logits 预处理 + 采样 |

注意力后端挑 `layers/attention/torch_native_backend.py` 入门,它用 PyTorch 自带算子,最好懂;看明白后再看 `layers/attention/triton_backend.py`。

**第一遍跳过**:`layers/` 里的量化与 MoE 通信、`models/` 里除 Llama / Qwen 外的模型。

### 自测

1. 为什么 decode 比 prefill 更适合用 CUDA graph?
2. 一批里有 5 个请求,重放 8 的图,假请求会不会污染 KV?

<details><summary>参考答案</summary>

1. decode 每个请求固定一个 token,形状只随批大小变化;prefill 的 token 总数每次都不同。
2. 不会。假请求指向占位行和占位槽位,见阶段 5。
</details>

---

## 阶段 8:处理结果与请求收尾

**目标**:讲清一个 token 从采样出来到发给用户,以及请求结束时按什么顺序释放资源。

**必读约 730 行**

### 看图

```mermaid
flowchart TD
    A[process_batch_result] --> B[等 copy_done<br/>结果已拷到 CPU]
    B --> C{逐行:请求还在批里吗?}
    C -- 不在 --> C1[丢弃这一行]
    C -- 在 --> D{是分块的中间段?}
    D -- 是 --> D1[不产生 token]
    D -- 否 --> E[追加到 output_ids]
    E --> F[update_finish_state]
    F -- 没结束 --> G[prefill:把 prompt 插入树<br/>decode:什么都不做]
    F -- 结束 --> H[RequestRetirer.release<br/>插入树 → 释放 → 解锁 → 归还行]
    G --> I[stream_output<br/>发给 Detokenizer]
    H --> I
```

### 按这个顺序读

| 顺序 | 函数 | 带着什么问题读 |
|---|---|---|
| 1 | `managers/scheduler_components/batch_result_processor.py::SchedulerBatchResultProcessor.process_batch_result_decode` | 先读 decode,更简单 |
| 2 | `managers/scheduler_components/batch_result_processor.py::SchedulerBatchResultProcessor._handle_finish_state_updated_req` | 结束后走哪条路 |
| 3 | `managers/scheduler_components/batch_result_processor.py::SchedulerBatchResultProcessor.process_batch_result_prefill` | 多了分块与 logprob |
| 4 | `managers/scheduler_components/request_retirer.py::RequestRetirer` | abort、release、retract 有什么不同 |
| 5 | `managers/scheduler_components/request_list.py::move` | 列表之间如何搬家 |
| 6 | `managers/scheduler.py::Scheduler.abort_request` | 用户中途取消,要去几个地方找它 |

`free_group_begin()` / `free_group_end()` 的作用是把这一批里的多次释放攒起来一次做,减少零碎的 GPU 操作。

### 自测

1. 用户断开连接,请求正好在 GPU 上跑,能立刻释放 KV 吗?
2. 为什么 decode 每步不把新 token 插入树?

<details><summary>参考答案</summary>

1. 看 `abort_request`:正在跑的请求只打上"要结束"的标记(`to_finish`),等这一步的结果回来再统一收尾。
2. 每步都插入要反复遍历树,CPU 开销大;结束时一次插入即可。
</details>

**到这里先停一下**:你已经走完一个请求的完整链路。合上代码,自己画一遍 1.5 和 1.6 的图。

---

## 阶段 9:压力之下:分块、混合、撤回、抢占

**目标**:分清四个常被混为一谈的机制。

**必读约 440 行**

| 机制 | 解决什么 | 默认 |
|---|---|---|
| 分块 prefill(chunked prefill) | 一个超长 prompt 占住 GPU,别人都卡住 | 开,大小按显存定 |
| 混合批(mixed chunk) | 把 decode 塞进 prefill 批里一起跑 | 关 |
| 撤回(retract) | decode 越长越多,显存不够了 | 总是启用 |
| 优先级抢占(preempt) | 高优先级请求等不及 | 关,需要开优先级调度 |

### 9.1 分块 prefill

一个长度 10 的 prompt,每步最多算 4 个:

```text
step 1   [0 1 2 3]                  不产生 token,KV 写好,stash
step 2            [4 5 6 7]         不产生 token,KV 写好,stash
step 3                     [8 9]    最后一段,产生第一个 token
                                    还剩 2 个 token 的额度,可以给别的请求
```

规则:**同一时刻只允许一个没算完的分块请求**(`chunked_req`)。每一步都先照顾它,再从队列取别的。

### 看图:分块请求为什么不能并入 running_batch

```mermaid
flowchart LR
    A[last_batch<br/>已算完的 X<br/>没算完的 Y] --> B[filter_batch<br/>把 Y 排除]
    B --> C[X 并入 running_batch<br/>开始 decode]
    A --> D[stash_chunked_request<br/>Y 的 KV 存好]
    D --> E[下一步 add_chunked_req<br/>继续算 Y]
```

### 9.2 混合批

`mix_with_running` 的窍门:**一次 decode 就是一次长度为 1 的 prefill**。于是把 decode 请求当成 `extend_len = 1`、前缀等于其余全部长度的 prefill 拼进来,模型一次就都算了。

### 9.3 撤回

```mermaid
flowchart TD
    A[update_running_batch] --> B[去掉在途结果里<br/>肯定会到长度上限的请求]
    B --> C{check_decode_mem<br/>下一步装得下?}
    C -- 够 --> D[ratio 略降<br/>prepare_for_decode]
    C -- 不够 --> E{有请求马上要结束?}
    E -- 有 --> F[这一步不 decode<br/>等它们释放]
    E -- 没有 --> G[retract_decode<br/>一个个撤,直到装得下]
    G --> H[被撤的回到 waiting_queue<br/>ratio 重新估算]
    H --> I[剩下的 prepare_for_decode]
```

默认先撤**输出最短**的(一样长时撤输入最长的):已生成得少,重算损失小。至少留一个;如果只剩一个还装不下,就中止它,而不是让服务崩溃。

撤回后,`output_ids` 保留,下次 prefill 会把"prompt + 已生成"一起重算。它自己的 KV 不会插入树,因为正急着要空间;不过 prompt 部分在 prefill 之后已经插入过树,如果还没被淘汰,重算时仍能命中。

### 9.4 优先级抢占

`preempt_to_schedule` 发生在**准入时**:新请求优先级足够高,就挑低优先级的正在跑的请求退回去。它和撤回共用释放逻辑,但触发原因完全不同:

```text
撤回:decode 时显存不够     → 不得不退
抢占:更重要的请求来了       → 主动让位
```

### 按这个顺序读

| 顺序 | 函数 | 带着什么问题读 |
|---|---|---|
| 1 | `managers/schedule_policy.py::PrefillAdder.add_chunked_req` | 下一段取多长 |
| 2 | `managers/scheduler.py::Scheduler.stash_chunked_request` | 两段之间,KV 存在哪 |
| 3 | `managers/schedule_batch.py::ScheduleBatch.mix_with_running` | 找到 `[1] * running_bs` |
| 4 | `managers/scheduler.py::Scheduler.update_running_batch` | 这次读完整 |
| 5 | `managers/schedule_batch.py::ScheduleBatch.check_decode_mem` | 需要多少新页 |
| 6 | `managers/schedule_batch.py::ScheduleBatch.retract_decode` | 循环的停止条件 |
| 7 | `managers/schedule_batch.py::ScheduleBatch._get_decode_retraction_order` | 排在末尾的先被撤 |
| 8 | `managers/schedule_policy.py::PrefillAdder.preempt_to_schedule` | 为什么要先算清能腾出多少再动手 |

### 自测

1. 日志里频繁出现 `KV cache pool is full. Retract requests.`,可以调什么?
2. 分块大小调小,TTFT(首字延迟)和 ITL(字间延迟)分别怎么变?

<details><summary>参考答案</summary>

1. 调高 `--schedule-conservativeness`,让准入更保守;或调大 KV 池、降低 `--max-running-requests`。
2. 每步 prefill 更短,其他请求的卡顿变轻;但长 prompt 要更多步才算完,它自己的 TTFT 变差。注意 SGLang 默认 prefill 优先,只缩小分块、不开混合批或 `prefill_decode_interval`,连续的 prefill 仍会挡住 decode。
</details>

**配套测试**:`test/registered/unit/managers/test_retraction_order.py`、`test/registered/unit/managers/test_scheduler_chunked_req_gate.py`、`test/registered/unit/managers/test_scheduler_prefill_decode_interval.py`

**小实验**(需要 GPU):设环境变量 `SGLANG_TEST_RETRACT=1` 启动,调度器会定期强制撤回,确认最终输出仍然正常。

---

## 阶段 10:Overlap 调度(默认模式,主线终点)

**目标**:讲清"上一步的 token 还不知道,下一步怎么就能调度",以及由此带来的三个麻烦。

**必读约 1260 行**

### 看图:省下的是哪段时间

```text
普通模式:CPU 干活时,GPU 空闲(idle)
CPU  |sched1|run1|......wait......|proc1|sched2|run2|......wait......|proc2|
GPU              |======fwd1======|      idle       |======fwd2======|

Overlap 模式:fwd2 在跑时,CPU 处理第 1 步的结果,并调度第 3 步
CPU  |sched1|run1|sched2|run2|wait|proc1|sched3|run3|wait|proc2|
GPU              |======fwd1======|=========fwd2=========|==fwd3==...
```

图中 `sched` = 调度,`run` = 把任务派给 GPU,`proc` = 处理结果,`fwd` = 前向。

### 关键问题:输入从哪来

第 2 步 decode 的输入是第 1 步采样的 token。CPU 还没拿到它,但**它就在 GPU 上**,不必绕道 CPU:

```mermaid
sequenceDiagram
    participant C as CPU 调度
    participant G as GPU
    participant F as FutureMap(GPU 上的一张表)

    C->>G: 发出第 1 步
    C->>C: 调度第 2 步(只知道长度 +1,不知道是哪个 token)
    C->>G: 发出第 2 步
    G->>F: 第 1 步采样完,写入 output_tokens_buf[请求行号]
    C->>C: 等第 1 步拷回 CPU,处理结果
    F->>G: 第 2 步开始时按行号取出 token,作为 input_ids
```

调度第 2 步只需要知道**长度**:每个请求多一个位置、要不要新页。token 具体是几,模型关心,调度器不关心。这就是 overlap 能成立的原因。

### 看图:循环顺序的变化

```mermaid
flowchart TD
    A[收请求] --> B{必须先看上一步结果?}
    B -- 是 --> B1[提前处理第 N-1 步]
    B -- 否 --> C
    B1 --> C[调度第 N 步]
    C --> D[发出第 N 步,不等它完成]
    D --> E[WAR barrier]
    E --> F[批的副本 + 结果句柄<br/>放进 result_queue]
    F --> G[处理第 N-1 步的结果<br/>如果前面没处理过]
    G --> H[需要时才采样第 N 步]
    H --> A
```

### 三个麻烦,三种应对

**麻烦一:请求已经结束,却多跑了一步。** 第 1 步输出 EOS,但 CPU 知道时第 2 步已经发出。

- 因长度结束的,可以提前算出来,`_reqs_finishing_inflight` 直接不让它进下一步。
- 因 EOS 结束的没法预知,只能多跑一步,处理结果时由 `still_in_batch` 判断并丢弃那一行。

**麻烦二:CPU 和 GPU 抢同一块数据。** 前向还在读 `req_to_token`,调度器已经想为下一步改它。`_apply_war_barrier`(WAR = write after read,读完才能写)让后来的写排在前面的读之后。它只在 GPU 队列里排顺序,**不会让 CPU 停下来**。

**麻烦三:结构化输出需要上一步的真实 token。** 语法状态机要先吃下上一个 token,才知道下一个允许什么。于是把采样推迟到处理完上一步结果之后(`launch_batch_sample_if_needed`),必要时干脆提前处理(`should_process_last_batch_early`)。

### 三条 CUDA stream

| stream | 干什么 |
|---|---|
| `schedule_stream` | 调度时的 GPU 小操作:分配、改 `req_to_token` |
| `forward_stream` | 模型前向 |
| `copy_stream` | 把结果拷回 CPU |

同一条 stream 上的操作按顺序执行;不同 stream 之间没有顺序,除非显式 `wait`。这部分注释要写明"谁等谁"。

### 按这个顺序读

| 顺序 | 函数 | 带着什么问题读 |
|---|---|---|
| 1 | `managers/scheduler.py::Scheduler.event_loop_overlap` | 和 normal 版并排对比 |
| 2 | `managers/scheduler.py::Scheduler.init_overlap` | stream、FutureMap 何时建立 |
| 3 | `managers/scheduler.py::Scheduler.run_batch` | 这次读 `enable_overlap` 分支 |
| 4 | `managers/overlap_utils.py::resolve_forward_inputs` | prefill、decode、混合三种来源 |
| 5 | `managers/overlap_utils.py::FutureMap` | 先只看 `output_tokens_buf` |
| 6 | `managers/scheduler.py::Scheduler._forward_isolation` | 为什么前向前后要保存和恢复批的字段 |
| 7 | `managers/scheduler.py::Scheduler._apply_war_barrier` | 细粒度和粗粒度两种等待 |
| 8 | `managers/schedule_batch.py::ScheduleBatch.copy` | 副本里保留了什么 |
| 9 | `managers/scheduler.py::Scheduler.launch_batch_sample_if_needed` | 推迟采样 |
| 10 | `managers/scheduler.py::Scheduler._reqs_finishing_inflight` | 提前剔除 |
| 11 | `managers/scheduler.py::Scheduler.still_in_batch` | 事后丢弃 |

顺带一提:非 overlap 的普通路径也通过 `FutureMap` 传递 token,这样两种模式共用一套取输入的代码。

### 自测

1. `result_queue` 里为什么放 `batch.copy()`,不放 `batch`?
2. 请求因 EOS 结束后 KV 被释放,而多跑的那一步可能还在写这些槽位。为什么不会弄坏别人的数据?

<details><summary>参考答案</summary>

1. 下一轮调度会对同一个批对象做 `filter` 和 `merge`,行数会变,届时就和上一步的结果对不上了。
2. 新拿到这些槽位的请求,会在**更晚的前向**里写入自己的 KV。同一条 `forward_stream` 按顺序执行,所以旧的写一定在新的写之前,随后被覆盖。
</details>

**对照实验**(需要 GPU):同样的负载,分别带和不带 `--disable-overlap-schedule`,比较吞吐,再用 profiler 看两步前向之间的空隙。做法见 `docs/docs/developer_guide/benchmark_and_profiling.mdx`。

---

## 阶段 11:多卡:TP、PP、DP(选读)

**必读约 380 行**

| 方式 | 怎么切 | 调度上的影响 |
|---|---|---|
| TP 张量并行 | 每层切成几份 | 每张卡的调度结果必须完全相同 |
| PP 流水线并行 | 按层切成几段 | 同时有多个微批在途,用 `event_loop_pp` |
| DP 数据并行 | 整个模型复制几份 | 前面加一个 `DataParallelController` 分发请求 |
| DP attention | 注意力各算各的,MoE 专家一起算 | **每一步各卡都要对齐**,没活干的卡也得跑空批 |

### 看图:DP attention 为什么要空批

```mermaid
flowchart LR
    subgraph 这一步
        A[DP0:有请求] --> M[MoE 层<br/>需要所有卡一起通信]
        B[DP1:没请求<br/>用 idle batch 顶上] --> M
    end
    M --> C[DP0 继续]
    M --> D[DP1 丢弃结果]
```

如果 DP1 不参加,DP0 会在通信处永远等下去。多卡卡死的常见原因就是**各卡走了不同的分支**。

| 顺序 | 函数 |
|---|---|
| 1 | `managers/data_parallel_controller.py::DataParallelController.event_loop` |
| 2 | `managers/data_parallel_controller.py::DataParallelController.round_robin_scheduler` |
| 3 | `managers/scheduler_components/dp_attn.py::prepare_mlp_sync_batch_raw` |
| 4 | `managers/scheduler_components/dp_attn.py::SchedulerDPAttnAdapter.get_idle_batch` |
| 5 | `managers/scheduler_pp_mixin.py::SchedulerPPMixin.event_loop_pp` |

官方文档:`docs/docs/advanced_features/dp_dpa_router_guide.mdx`、`docs/docs/advanced_features/pipeline_parallelism.mdx`。

---

## 阶段 12:PD 分离(选读)

prefill 吃算力,decode 吃显存带宽,放在一起会互相拖累。PD 分离让它们跑在不同的机器上,中间传 KV。

**必读约 640 行**

```mermaid
sequenceDiagram
    participant P as Prefill 节点
    participant D as Decode 节点
    Note over P,D: 同一个请求会同时发给两边
    D->>D: PreallocQueue:预留 KV 空间
    D->>P: 握手,告知 KV 写到哪里
    P->>P: BootstrapQueue 完成后进入 waiting
    P->>P: 跑 prefill
    P->>D: 传输 KV(TransferQueue 里轮询)
    D->>D: 跳过 prefill 前向,直接并入 decode
```

**先读两个文件开头的说明**:`disaggregation/prefill.py` 和 `disaggregation/decode.py` 的顶部都用十几行写清了请求经过的队列。然后:

| 顺序 | 函数 |
|---|---|
| 1 | `disaggregation/prefill.py::PrefillBootstrapQueue` |
| 2 | `disaggregation/prefill.py::SchedulerDisaggregationPrefillMixin.event_loop_overlap_disagg_prefill` |
| 3 | `disaggregation/decode.py::SchedulerDisaggregationDecodeMixin.event_loop_overlap_disagg_decode` |

传输后端(`disaggregation/mooncake/`、`disaggregation/nixl/` 等)先当黑盒。`disaggregation/fake/` 是假后端,适合理解接口。`decode.py` 很长,只追"一个请求如何在三个队列间移动"。

---

## 阶段 13:HiCache 多级缓存(选读)

显存里的缓存满了就得删。HiCache 把它们挪到 CPU 内存,甚至远端存储,下次命中再搬回来。

```mermaid
flowchart LR
    L1[L1 显存] -- 写回 --> L2[L2 主机内存]
    L2 -- 写回 --> L3[L3 存储<br/>文件 / 远端]
    L3 -- 预取 --> L2
    L2 -- load back --> L1
```

**必读约 230 行**

| 顺序 | 函数 / 文件 |
|---|---|
| 1 | `docs/docs/advanced_features/hicache_design.mdx`(先看设计文档) |
| 2 | `managers/schedule_policy.py::PrefillAdder.add_one_req` 里 `needs_host_load_back` 那段(阶段 4 跳过的) |
| 3 | `mem_cache/unified_radix_cache.py::UnifiedRadixCache.init_load_back` |
| 4 | `managers/cache_controller.py`(异步拷贝与存储线程) |

带着一个问题读:**搬运是异步的,前向怎么知道数据已经搬到?**

---

## 阶段 14:投机解码与结构化输出(选读)

### 投机解码

用小模型一次猜几个 token,大模型一次验证,猜对的全收下。

```text
草稿:  the  cat  sat  on
验证:   ✓    ✓    ✗            → 收下 the、cat,第三个用大模型自己的答案
这一步得到 3 个 token,只做了一次大模型前向
```

对调度的影响:一步可能提交多个 token。这正是 `kv_committed_len`(已确认)和 `kv_allocated_len`(已分配)必须分开的原因。

| 顺序 | 文件 |
|---|---|
| 1 | `speculative/spec_registry.py`:支持哪些算法 |
| 2 | `speculative/base_spec_worker.py`:公共接口 |
| 3 | `speculative/ngram_worker.py`:不需要草稿模型,最短,先读它 |
| 4 | `speculative/eagle_worker_v2.py`:EAGLE,生产常用 |

### 结构化输出

每步用语法算出允许哪些 token,把其他 token 的 logits 设为负无穷。

| 顺序 | 文件 |
|---|---|
| 1 | `constrained/base_grammar_backend.py`:接口 |
| 2 | `constrained/grammar_manager.py`:语法编译较慢,所以有单独的等待队列 |
| 3 | `constrained/xgrammar_backend.py`:xgrammar 后端 |

---

# 第三部分:srt 目录全景

**精读** = 主线的一部分,建议写注释;**选读** = 做到相关工作时再看;**跳过** = 知道它是干什么的即可。

### 精读

| 目录 / 文件 | 是什么 | 对应阶段 |
|---|---|---|
| `managers/` | 调度器、分词、反分词、批、策略,全书的中心 | 1–4、8–11 |
| `managers/scheduler_components/` | 从 Scheduler 拆出来的零件 | 1、8、11 |
| `mem_cache/` | KV 池、分配器、前缀缓存、HiCache | 5、6、13 |
| `model_executor/` | 模型执行、CUDA graph | 7 |
| `entrypoints/` | `Engine` 与 HTTP 服务,只精读 `engine.py` 的启动部分 | 1 |

### 选读

| 目录 / 文件 | 是什么 | 建议 |
|---|---|---|
| `layers/` | 注意力后端、线性层、采样器、量化、MoE | 阶段 7 只读点到的几个文件 |
| `models/` | 各模型实现 | 读 `llama.py`,再读一个你工作中用的 |
| `sampling/` | 采样参数、惩罚项 | 做采样相关需求时读 |
| `disaggregation/` | PD 分离 | 阶段 12 |
| `speculative/` | 投机解码 | 阶段 14 |
| `constrained/` | 结构化输出 | 阶段 14 |
| `distributed/` | 进程组、通信、多卡启动 | 做多卡时读 `parallel_state.py` |
| `configs/` | 模型配置、设备配置 | 查字典 |
| `arg_groups/` | 参数声明与默认值推导 | 想知道"默认值从哪来"时查 |
| `server_args.py` | 汇总参数,生成命令行选项 | 查字典 |
| `runtime_context.py` | 发布最终配置,提供 `get_xxx()` | 看 `publish` 与各个 `get_xxx` |
| `environ.py` | 所有 `SGLANG_*` 环境变量 | 查字典 |
| `observability/` | 指标、耗时统计、日志 | 做性能分析时读 |
| `session/` | 多轮会话复用 KV | 做多轮对话时读 |
| `lora/` | 多 LoRA 混合服务 | 按需 |
| `eplb/` | MoE 专家负载均衡 | 按需 |
| `batch_overlap/` | 把一批拆成两半交错执行(TBO) | 做大规模 MoE 时读 |
| `beam_search/` | 束搜索 | 按需 |
| `dllm/` | 扩散式语言模型的调度 | 按需 |
| `model_loader/` | 加载权重 | 按需 |
| `kv_canary/` | 在 KV 里放"哨兵",检测 KV 错乱 | 排查输出异常时很有用 |
| `debug_utils/` | 脚本化测试、转储、对比工具 | 排查问题时看 |

### 跳过

| 目录 / 文件 | 是什么 |
|---|---|
| `hardware_backend/` | NPU、TPU、MLX 等非 NVIDIA 硬件的实现 |
| `platforms/` | 各硬件平台的能力描述 |
| `rocm_muse_spark/` | 特定 AMD 模型路径 |
| `multimodal/` | 图像、视频、音频预处理 |
| `function_call/` | 各模型工具调用格式的解析 |
| `parser/` | 对话模板、推理内容解析 |
| `tokenizer/` | tiktoken 适配 |
| `hf_transformers/` | 对 HuggingFace 库的适配 |
| `compilation/` | `torch.compile` 分段编译后端 |
| `kernel_plugins/` | 厂商整图内核插件(实验性) |
| `monokernels/` | 旧导入路径的兼容入口 |
| `autotune_configs/` | 内核自动调优结果,是数据不是代码 |
| `batch_invariant_ops/` | 让结果不随批大小变化的算子(确定性推理) |
| `plugins/` | 插件机制 |
| `connector/` | 从 S3、Redis 等读取权重 |
| `weight_sync/` | 强化学习场景的权重同步 |
| `weight_cache/` | 进程间共享权重缓存 |
| `checkpoint_engine/` | 对接外部权重更新引擎 |
| `elastic_ep/` | 弹性扩缩 MoE 专家 |
| `ray/` | 用 Ray 启动 |
| `rust_server/` | Rust 版服务入口的 Python 侧 |
| `rust_extensions/` | Rust 扩展的加载与构建 |
| `state_capturer/` | 捕获 MoE 路由等中间状态 |
| `utils/` | 通用工具函数,遇到再查 |
| `constants.py` | 少量常量 |

---

# 第四部分:源码注释准则

## 4.1 目标读者与验收标准

**读者**:读过 nano-vllm,没读过 SGLang。

**一条注释是否合格,只看一个问题**:读者只看这段注释和代码,不去查别的文件,能不能说出"这段在干什么、为什么要这样"?

## 4.2 六条原则

**① 先说为什么,再说做什么。** 代码已经写明了"做什么"。

```python
# ✗ 把 seq_lens 加 1
# ✓ 这一步每个请求多算一个 token,长度加 1。
#   这里新建张量而不是用 +=:overlap 模式下上一步的前向可能还在读旧张量。
self.seq_lens = self.seq_lens + 1
```

**② 说人话。** 句子短,一句一件事。术语第一次出现时当场解释。

```python
# ✗ 对 in-flight 请求的 KV footprint 做 conservative estimation 以规避 OOM
# ✓ 估一下正在跑的请求将来还要占多少显存,免得现在放进来太多、之后不够用。
```

**③ 用 nano-vllm 作参照。** 有对应物就写出来,并说清差别。

```python
# [对照 nano-vllm] 相当于 Scheduler.preempt():显存不够时把请求退回等待队列。
# 区别:nano-vllm 退队尾的请求;这里默认退"已生成最短"的,重算损失最小。
```

**④ 用具体数字。** 一个小例子胜过三句描述。数字要小,能心算。

```python
# 例:page_size=4,请求已有 6 个 token,占 2 页(第 2 页还剩 2 格)
#     → 下一步不用新页。等到有 8 个 token 时(8 % 4 == 0),才要新页。
```

**⑤ 敢于写"跳过"。** 可选特性的分支要标 `[略过]`,说明它是什么、何时才会进来;里面的每一行只写一句短话。

```python
# [略过] 仅 HiSparse(稀疏注意力 + 主机内存)使用,普通模型 enable_hisparse=False。
```

**⑥ 不确定就标出来。** 编造的解释比没有解释更糟。

```python
# [待确认] 猜测:这里清零是为了防止下一批误用旧值。没找到直接证据,需看测试或 git blame。
```

## 4.3 统一标记

整个项目只用这几个标记,便于搜索:

| 标记 | 用途 |
|---|---|
| `[对照 nano-vllm]` | 和 nano-vllm 的对应与差别 |
| `[图]` | 下面是示意图 |
| `[例]` | 带具体数字的例子 |
| `[状态]` | 这里改变了哪些重要状态 |
| `[形状]` | 张量的形状、类型、所在设备 |
| `[并发]` | 涉及 CUDA stream、多进程或多卡顺序 |
| `[坑]` | 容易看错或改错的地方 |
| `[略过]` | 可选特性,第一遍不看 |
| `[待确认]` | 还没弄清 |

搜出所有没弄明白的地方:

```bash
grep -rn "\[待确认\]" python/sglang/srt
```

## 4.4 哪里要写,写多细

详注的函数要**逐行注释**:每条语句上面都有一条中文注释,参数和字典里的每一项也尽量写。
只有这些可以不写:打印日志、导入依赖、docstring、只有括号的行、以及 `else:` / `try:` / `finally:` 这类只起连接作用的行。

按重要程度分三档:

| 档位 | 适用 | 要写什么 |
|---|---|---|
| **详注** | 第二部分"按这个顺序读"表里的函数 | 函数头模板 + 流程图 + 逐行注释 + 至少一个数字例子 |
| **简注** | 被详注函数直接调用的辅助函数 | 两三行:干什么、返回什么、有什么副作用 |
| **标注** | 可选特性分支、兼容代码 | 一行 `[略过]` |

逐行注释之外,每个代码段开头仍然要有一条说明这一段在做什么:先看段说明,再看每一行。通常 5 到 15 行代码算一段。
简单的语句一句短话就够;重要的语句要写清**为什么**,最好带数字例子。

## 4.5 模板

### 文件头

```python
# ============================================================
# 【这个文件管什么】一两句话。
# 【在全局的位置】谁调用它 → 它 → 它调用谁
# 【对照 nano-vllm】对应哪个文件,最大的不同是什么
# 【建议阅读顺序】函数 A → 函数 B → 函数 C
# 【第一遍可跳过】哪些类或函数,原因
# ============================================================
```

### 类

```python
# 【一句话】这个类代表什么
# 【谁创建,活多久】由谁创建;整个进程一份 / 每个请求一份 / 每步一份
# 【关键字段】只列看懂主流程必需的,按用途分组
# 【不变式】永远成立的规则。例:cache_protected_len <= kv_allocated_len
```

### 函数

```python
# 【干什么】一句话
# 【何时被调用】谁在什么时机调用
# 【输入 / 输出】只写看名字看不出来的
# 【副作用】改了哪些外部状态(最重要,别漏)
# 【流程图】见下
# 【对照 nano-vllm】
# 【坑】
```

没内容的项直接删掉,不要写"无"。

### 张量

凡是第一次出现的张量,都写全四件事:形状、每一维的含义、数据类型、在 CPU 还是 GPU。

```python
# [形状] input_ids: [这一步所有请求的 token 总数], int64, GPU
#        多个请求首尾相接,没有 padding。例:A 要算 3 个,B 要算 2 个 → 长度 5
```

### 状态变化

改动 `Req`、`ScheduleBatch`、KV 池、基数树时,写成"之前 → 之后":

```python
# [状态] 以 A 请求为例(prompt 8 个 token,第一次 decode):
#          kv_committed_len: 8 → 9
#          kv_allocated_len: 8 → 9
#          output_ids:       不变(新 token 要等结果处理时才追加)
```

### 并发

回答三个问题:**谁在写、谁在读、靠什么保证先后**。

```python
# [并发] 写:schedule_stream 接下来会改 req_to_token
#        读:forward_stream 上刚发出的前向还在读它
#        顺序:让 schedule_stream 等到"读完"事件。只在 GPU 队列里排序,CPU 不停顿。
```

## 4.6 图示准则

**源码里用 ASCII 图,Markdown 文档里用 Mermaid。** 编辑器看不到渲染后的 Mermaid。

| 想表达 | 用什么图 |
|---|---|
| 判断和分支 | 流程图 |
| 多个进程、CPU 与 GPU 的来回 | 时序图 |
| 请求在队列间移动 | 状态图 |
| 长度、区间、KV 归属 | 数轴 |
| overlap、stream | 时间轴 |
| 查表关系(`req_to_token`) | 带真实数字的小表格 |

规则:

1. **一张图只讲一件事**,节点不超过 12 个。超过就拆。
2. 图里的函数名、变量名和代码**完全一致**,读者才能搜到。
3. 源码中的 ASCII 图宽度不超过 80 列。中文占两格,容易错位;需要对齐的地方用英文和数字,中文放在行尾。
4. 图画完,代码改了,图也要改。过期的图比没有图更坑人。

常用的四种 ASCII 图,可直接套用:

```text
(1) 流程                      (2) 数轴
  waiting_queue                 0        3              8
       |                        |--hit---|---to run-----|
       v                             prefix_len    extend_end
  match prefix
       |                      (3) 时间轴
       v                        CPU |sched2|run2|wait|proc1|
  budget ok? --no--> stop       GPU |======fwd1======|==fwd2==
       | yes
       v                      (4) 查表
  can_run_list                  req_to_token[7] = [40, 41, 42, 50]
                                                    \_________/
                                                    shared with row 8
```

## 4.7 完整示例一:主循环(详注)

原函数是 `managers/scheduler.py::Scheduler.event_loop_normal`。示例里的代码与源码一致,只加了注释。

<!-- example: managers/scheduler.py::Scheduler.event_loop_normal -->
```python
# 【干什么】调度器的主循环(非 overlap 版)。进程启动后就一直待在这里。
# 【何时被调用】_dispatch_event_loop_once 选中它时:关闭 overlap、单 PP、非 PD 分离。
# 【副作用】每轮更新 self.running_batch、self.last_batch、waiting_queue。
#
# [图]
#   ingest_requests --> get_next_batch_to_run --> run_batch --> process_batch_result
#         ^                                                              |
#         +--------------------------- next step ------------------------+
#
# [对照 nano-vllm] 就是 LLMEngine.step() 外面套一个 while True。
#   schedule()    -> get_next_batch_to_run
#   model_runner  -> run_batch
#   postprocess() -> process_batch_result
#   区别:nano-vllm 由调用者驱动,请求做完就停;这里是常驻服务,没请求也继续转。
def event_loop_normal(self):
    """A normal scheduler loop."""
    while True:
        if self.gracefully_exit:
            break
        self.increment_scheduler_iterations()

        # 第 1 段:收请求。
        # 非阻塞:没有新请求就立刻往下走,因为老请求还等着 decode。
        # [并发] 多卡时只有 rank 0 连着 socket,收到后广播,保证各卡的队列一致。
        self.ingest_requests()
        if self.pause_state.paused:
            # [略过] 引擎被外部暂停(例如在线换权重)时,只收请求,不跑模型。
            self._record_scheduler_state_for_paused_engine()
            continue

        # 第 2 段:决定这一步跑谁。
        # 要传入 last_batch:上一步若是 prefill,里面的请求此刻才并入 running_batch。
        plan = self.get_next_batch_to_run(
            running_batch=self.running_batch, last_batch=self.last_batch
        )
        self.running_batch = plan.running_batch
        batch = plan.batch_to_run
        self.cur_batch_for_debug = batch

        # 第 3 段:跑模型,并立刻处理结果。
        if batch:
            result = self.run_batch(batch)
            # [坑] 这里会等 GPU 算完,CPU 和 GPU 轮流干活、互相等待。
            #      event_loop_overlap 就是为了消除这段等待。
            self.process_batch_result(batch, result)
        else:
            # 没活干:检查 KV 有没有泄漏,并重置一些状态。
            self._sched_idled = True
            self.on_idle()

        # [状态] 记住这一步跑了什么,供下一轮合并使用。空闲时是 None。
        self.last_batch = batch
        self.invariant_checker.run(CheckPhase.BUSY, batch)
```

## 4.8 完整示例二:张量与状态(节选)

原函数是 `managers/schedule_batch.py::ScheduleBatch.prepare_for_decode`,只保留普通模型会走到的部分。

<!-- example: managers/schedule_batch.py::ScheduleBatch.prepare_for_decode -->
```python
# 【干什么】把批切换到 decode 状态:给每个请求准备好"再放一个 token"的位置。
# 【何时被调用】update_running_batch 的最后一步,此时已确认显存够用。
# 【副作用】从 KV 池拿走槽位;每个请求的 KV 长度 +1。
# [对照 nano-vllm] 相当于 BlockManager.may_append() + ModelRunner.prepare_decode()。
#
# [例] 两个请求,已有长度分别是 8 和 5,page_size=1:
#        seq_lens       [8, 5]   -> [9, 6]
#        out_cache_loc  (new)       [73, 74]   新 token 的 KV 写到这两个槽位
def prepare_for_decode(self):
    self.forward_mode = ForwardMode.DECODE
    # (省略)清掉 prefill 留下的字段;[略过] Mamba、投机解码、beam search 分支

    # 每个请求分配 1 个槽位,同时写进 req_to_token,之后的前向才查得到。
    # [形状] out_cache_loc: [请求数], GPU
    self.out_cache_loc = alloc_for_decode(self, token_per_req=1)

    for req in self.reqs:
        req.decode_batch_idx += 1

    # [并发] 必须新建张量。overlap 模式下,上一步的前向可能还拿着旧张量在算,
    #        原地 += 会把它的输入改掉。
    self.seq_lens = self.seq_lens + 1
    self.seq_lens_cpu = self.seq_lens_cpu + 1
    self.orig_seq_lens = self.orig_seq_lens + 1
    # 总和用到时再算,这里先作废旧值。
    self.seq_lens_sum = None

    # [坑] 这里没有设置 input_ids!
    #      输入 token 是上一步采样的结果,由 resolve_forward_inputs
    #      在前向开始前从 FutureMap(GPU 上的表)里取。
```

## 4.9 完整示例三:并发(节选)

原函数是 `managers/scheduler.py::Scheduler.event_loop_overlap`,只保留主干。

<!-- example: managers/scheduler.py::Scheduler.event_loop_overlap -->
```python
# 【干什么】overlap 版主循环(默认)。GPU 算第 N 步时,CPU 去处理第 N-1 步的结果。
#
# [图] 数字是步号
#   CPU  |sched1|run1|sched2|run2|wait|proc1|sched3|run3|wait|proc2|
#   GPU              |======fwd1======|=========fwd2=========|==fwd3==...
#                                     ^ 前向之间几乎没有空隙
#
# [坑] 调度第 N 步时,CPU 还不知道第 N-1 步生成了什么 token。能调度,
#      是因为调度只看长度;真正的 token 留在 GPU 上,由 FutureMap 直接传给下一步。
def event_loop_overlap(self):
    # (省略)初始化 result_queue 和 pop_and_process

    while True:
        # (省略)退出检查、收请求、暂停处理,与 normal 版相同

        # 例外情况:先处理上一步,再调度。典型原因是结构化输出:
        # 不知道上一个 token,就算不出下一步允许哪些 token。
        process_last_batch_early = self.should_process_last_batch_early(
            self.last_batch
        )
        if process_last_batch_early:
            pop_and_process()

        plan = self.get_next_batch_to_run(
            running_batch=self.running_batch, last_batch=self.last_batch
        )
        self.running_batch = plan.running_batch
        batch = plan.batch_to_run

        if batch:
            # 只是把活派给 GPU,不等算完就返回。
            batch_result = self.run_batch(batch)
            # [并发] 读:刚发出的前向在 GPU 上读 req_to_token 等共享数据
            #        写:CPU 接下来的调度会安排 GPU 修改它们
            #        顺序:让后面的写等前面的读。CPU 不停顿。
            self._apply_war_barrier()
            # [坑] 存副本。下一轮会对 batch 做 filter / merge,行数会变,
            #      不存副本就和这一步的结果对不上了。
            self.result_queue.append((batch.copy(), batch_result))
        else:
            batch_result = None

        # 处理第 N-1 步。此时第 N 步已在 GPU 上跑,CPU 花的时间不会让 GPU 闲着。
        if self.last_batch:
            if not process_last_batch_early:
                pop_and_process()

        # 多数情况采样已随前向完成,这里什么都不做。
        # 只有结构化输出等场景,才需要等上一步处理完再采样。
        if self.is_generation:
            self.launch_batch_sample_if_needed(batch_result, batch)

        self.last_batch = batch
```

## 4.10 操作规则:只加注释,不改行为

1. 只在学习分支上写。仓库自身的注释是英文、较精简,学习注释不要混进给上游的 PR。
2. 学习注释一律用 `#`,**不改也不新增文档字符串**。文档字符串是代码的一部分,有的会显示在接口文档里。
3. 不动任何代码,包括换行、改名和"顺手修一下"。发现疑似 bug,记到笔记里另行处理。
4. 保留原有英文注释,中文注释写在它上面。原注释常常记录了踩过的坑。
5. 一个文件或一个函数组提交一次,便于回看。

写完后用下面的脚本证明"只改了注释"。它比较两边的语法树,而注释不进语法树,所以两边必须完全相同:

<!-- script: comment_only -->
```python
# 用法(在仓库根目录):python3 check_comment_only.py release/v1.0.0
import ast
import subprocess
import sys

base = sys.argv[1]
files = subprocess.check_output(
    ["git", "diff", "--name-only", "--diff-filter=M", base, "--", "*.py"], text=True
).split()
bad = []
for path in files:
    old = subprocess.check_output(["git", "show", f"{base}:{path}"], text=True)
    with open(path, encoding="utf-8") as f:
        new = f.read()
    if ast.dump(ast.parse(old)) != ast.dump(ast.parse(new)):
        bad.append(path)
print("以下文件改动了代码:" if bad else f"通过:{len(files)} 个文件只改了注释", *bad)
sys.exit(bool(bad))
```

## 4.11 提交前检查清单

- [ ] 函数头写了"干什么"和"副作用"
- [ ] 解释了**为什么**,不是把代码翻译成中文
- [ ] 至少有一个能心算的数字例子
- [ ] 分支或时序复杂的函数配了图
- [ ] 有 nano-vllm 对应物的,写了对照和差别
- [ ] 新出现的张量写了形状和所在设备
- [ ] 涉及 stream 或多卡的,写了谁等谁
- [ ] 可选特性标了 `[略过]`,不懂的标了 `[待确认]`
- [ ] 图中的名字和代码一致
- [ ] 上面的脚本检查通过
- [ ] 隔一天自己重读,不看代码也能复述

---

# 附录

## A. 术语表

| 术语 | 含义 |
|---|---|
| extend / prefill | 计算 prompt(或其未命中缓存的部分),写入 KV |
| decode | 每步生成一个 token |
| continuous batching | 请求随到随进、随完随走,不必等一整批结束 |
| `waiting_queue` | 等待 prefill 的请求 |
| `running_batch` | 正在 decode 的批 |
| fill ids | prompt + 已生成的 token,prefill 时要"填进"KV 的全部内容 |
| retract | 显存不足时把请求退回等待队列 |
| checkpoint(KV) | 把请求自己的 KV 插入前缀缓存 |
| evict | 从前缀缓存中删除无人引用的 KV |
| `lock_ref` | 节点被多少请求引用,大于 0 就不能淘汰 |
| `out_cache_loc` | 这一步新 token 的 KV 写到哪些槽位 |
| overlap | CPU 调度与 GPU 前向同时进行 |
| in-flight | 已经发给 GPU、结果还没处理 |
| WAR | write after read,要等前面读完才能写 |
| bootstrap | PD 分离中,两端握手建立连接 |
| L1 / L2 / L3 | 显存 / 主机内存 / 外部存储 三级缓存 |

## B. 遇到问题先看哪里

| 现象 | 先看 |
|---|---|
| 请求一直排队 | `Scheduler._get_new_batch_prefill_raw` 的提前返回,然后是 `PrefillAdder.add_one_req` 的返回值 |
| 频繁撤回 | `NewTokenRatioTracker`、`ScheduleBatch.check_decode_mem` |
| 前缀缓存命中率低 | `Req.init_next_round_input`、`RadixKey` 的 `extra_key` 是否一致 |
| 怀疑 KV 泄漏 | `Scheduler.on_idle` 的自检、`release_kv_cache` |
| 输出乱码或串话 | 关掉 overlap、CUDA graph、前缀缓存,逐个打开,定位是哪一个 |
| 多卡卡死 | 各卡是否走了不同分支;查 `Scheduler.get_next_batch_to_run` 的 DP 同步部分 |
| 首字慢 | 排队时间、分块大小、缓存命中 |
| 出字卡顿 | prefill 插队:分块大小、混合批、`prefill_decode_interval` |

## C. 学完的标准

不看资料能做到下面几件事,主线就算读通了:

1. 画出进程图,标明进程间传递的对象。
2. 给定显存余量和一组请求,手算哪些能准入。
3. 解释一个请求从到达到结束,`req.kv` 四个长度的变化。
4. 说明 overlap 模式下 EOS 为什么会多跑一步,以及如何收拾。
5. 指出一个新调度策略该改哪几个函数,配哪些测试。

第 5 条很适合作为毕业练习:在 `CacheAgnosticPolicy` 里加一个"最短 prompt 优先"策略(只看 prompt 总长;已有的 `shortest-prefill-first` 看的是未命中缓存的长度),并为它写一个 CPU 单元测试。
