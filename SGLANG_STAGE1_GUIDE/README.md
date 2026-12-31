# 阶段 1 讲解：一条请求怎么走完 SGLang

这套讲解写给读过 nano-vllm、第一次读 SGLang 的人。学完它，你应该能**不看资料，画出一条请求经过的所有进程，并说出每一站传的是什么**。

## 怎么开始

在项目根目录打开 Jupyter（VS Code 直接打开 `.ipynb` 文件也可以），从第 1 讲开始，一格一格往下运行：

```bash
jupyter lab SGLANG_STAGE1_GUIDE
```

**概念、读源码、练习题**只需要 Python 3.10 以上和 Jupyter，不需要 GPU，也不需要安装 SGLang。小程序用了 `fork`，需要 Linux 或 macOS。

## 每一讲的结构

1. **背景**：nano-vllm 是怎么做的，SGLang 遇到了什么新情况。
2. **问题**：先自己想一分钟，带着问题去读源码。
3. **读源码**：按顺序点链接，每个链接都精确到行，并说明要看什么。
4. **讲解**：把刚读的代码串起来，配图和数字例子。
5. **练习**：给出骨架，把 `____` 换成你的代码，再运行下一格检查。答案折叠在检查的下面。
6. **观察**：用模拟器运行真实的 SGLang，看每一站发生了什么。
7. **检查自己**：几个小问题，答案折叠在下面。

检查结果有三种：✅ 通过；❌ 不对，后面写着原因；✏️ 还有空没填。

## 目录

| 讲 | 解决什么问题 | 主要文件 |
|---|---|---|
| [第 1 讲：为什么要拆成多个进程](01-为什么拆成多个进程.ipynb) | 整体长什么样 | （先建立全局印象） |
| [第 2 讲：启动](02-启动.ipynb) | 进程是谁启动的，怎么知道对方准备好了 | `engine.py` `scheduler.py` |
| [第 3 讲：请求发出去](03-请求发出去.ipynb) | 文本怎么变成调度器能用的消息 | `tokenizer_manager.py` |
| [第 4 讲：调度器收请求](04-调度器收请求.ipynb) | 为什么不能停下来等，多张卡怎么保持一致 | `request_receiver.py` `scheduler.py` |
| [第 5 讲：token 变回文字](05-token变回文字.ipynb) | 半个汉字怎么办 | `detokenizer_manager.py` `incremental_detokenize.py` |
| [第 6 讲：结果回到用户手里](06-结果回到用户手里.ipynb) | 几百条请求在等，怎么叫醒正确的那一条 | `tokenizer_manager.py` |
| [第 7 讲：配置从哪里读](07-配置从哪里读.ipynb) | 到处都是的 `get_schedule()` 是什么 | `runtime_context.py` |
| [第 8 讲：出问题时怎么办](08-出问题时怎么办.ipynb) | 用户断开、进程崩溃、正常退出 | 以上多个文件 |
| [第 9 讲：总复习](09-总复习.ipynb) | 检查是否真的读懂 | （自测） |

第 1 讲到第 6 讲是一条主线，请按顺序读。第 7 讲可以在任何时候插进来，看到 `get_xxx()` 觉得困惑时就去读。第 8 讲放在主线之后。

## 每一讲的练习

| 讲 | 要补全的代码 | 用模拟器观察 |
|---|---|---|
| 1 | 计算流水线能快多少 | |
| 2 | `wait_for_ready` | 启动过程 |
| 3 | `generate_request` 的登记和发送 | |
| 4 | 非阻塞收取、广播，以及一个多卡 bug | 连续批处理 |
| 5 | 增量反分词 `step` | 非流式请求每 50 个 token 发一次 |
| 6 | 分发结果、叫醒协程 | 一条流式请求的完整一圈 |
| 7 | 配置的补全、发布、读取 | |
| 8 | 取消请求、监视子进程 | 取消、崩溃 |
| 9 | 一个完整的迷你引擎 | |

## 安装模拟器（可选）

SGLang 自带一个模拟器（`tools/sglang-simulator`）。它运行**真实的**调度器、分词和反分词代码，只把模型计算换成"睡一小会儿"，所以没有 GPU 也能看到真实的运行过程。教程用 [`code/sim_trace.py`](code/sim_trace.py) 调用它，并且让假模型按剧本输出"你好吗"。

**不装也能学完**：没有安装时，笔记本会显示事先录好的输出（在 `code/sim_output/`）。

已经能运行 SGLang 的环境，只需要：

```bash
pip install -e tools/sglang-simulator
```

从零开始时，在项目根目录依次执行（需要先安装 [uv](https://docs.astral.sh/uv/)，约占 8 GB 磁盘）：

```bash
uv venv --python 3.12 .venv
```

```bash
source .venv/bin/activate
```

```bash
uv pip install -r python/pyproject.toml --index-strategy unsafe-best-match --prerelease allow
```

```bash
uv pip install jupyterlab -e tools/sglang-simulator
```

然后试一下，大约需要 40 秒：

```bash
python SGLANG_STAGE1_GUIDE/code/sim_trace.py --scenario stream
```

在 VS Code 里，记得把笔记本的内核选成 `.venv`。以上步骤只在 Linux 上验证过。模拟器只支持一个调度器进程，所以多卡广播的部分用小程序来演示。

## 关于链接

- 每个链接都指向一个**固定的提交**，所以以后源码再加注释，行号也不会错位。
- 链接上写着文件名和行号。想在本地编辑器里看，照着行号跳转即可。行号对应分支 `study/srt-notes`；对不上时，搜索函数名。
- 源码里标了 `[略过]` 的行，第一遍直接跳过。

## 读源码时的三条规矩

1. **只追主线**。看到 `rust_server`、`mm_`（图片）、`disagg`（PD 分离）、`dp`、`pp`、`lora`、`hook` 开头或包含它们的分支，一律当作"没开启"，跳过。
2. **先看函数上方的说明和图，再看函数体**。
3. **看不懂先记下来，继续往前走**。很多疑问在下一讲就有答案。
