"""用 SGLang Simulator 在 CPU 上运行真实的 SGLang，并打印每一站发生的事。

真的部分：Engine、TokenizerManager、Scheduler、DetokenizerManager、ZMQ、KV 缓存管理。
假的部分：模型。它不做计算，只睡一小会儿，然后按照"剧本"给出 token。

用法（在项目根目录运行，需要先装好 SGLang 的依赖）：
    python SGLANG_STAGE1_GUIDE/code/sim_trace.py --scenario stream

场景：
    startup    只看启动过程
    stream     一条流式请求，回答"你好吗"，其中"好"字被拆成两个 token
    two        两条请求，B 在 A 生成到一半时到达
    nonstream  一条非流式请求，生成 120 个 token
    abort      生成到一半时取消
    crash      生成到一半时，强行杀死调度器进程
"""

import argparse
import asyncio
import json
import os
import signal
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "tools" / "sglang-simulator"
# 每一步模型计算要睡多久（秒）。
STEP_SECONDS = 0.05
PROMPT = "请说："


def log(who: str, text: str) -> None:
    """打印一行追踪信息。所有进程都从同一个时间点开始计时。"""
    passed = time.time() - float(os.environ["SIM_TRACE_T0"])
    # 一次写完整行，避免多个进程的输出混在同一行里。
    line = f"▶ {passed:7.2f}s  {who}\t{text}\n"
    os.write(sys.stdout.fileno(), line.encode())


def wrap(cls, name: str, before=None, after=None) -> None:
    """在不改源码的前提下，在 cls.name 执行前后各插入一个动作。"""
    original = getattr(cls, name)

    def replaced(self, *args, **kwargs):
        if before is not None:
            before(self, *args, **kwargs)
        result = original(self, *args, **kwargs)
        if after is not None:
            after(self, result, *args, **kwargs)
        return result

    setattr(cls, name, replaced)


# ---------------------------------------------------------------- 调度器进程


def traced_scheduler_process(*args, **kwargs):
    from sglang_simulator.simulation.sglang.hook_bootstrap import (
        install_simulator_hooks,
    )

    install_simulator_hooks()
    import torch

    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process
    from sglang.srt.managers.scheduler_components.output_sender import SenderWrapper
    from sglang.srt.model_executor.model_runner import ModelRunner

    log("调度器", f"进程启动 pid={os.getpid()}，开始创建 Scheduler")
    current_reqs = []

    def on_input(self, recv_reqs):
        for req in recv_reqs:
            kind = type(req).__name__
            if kind == "TokenizedGenerateReqInput":
                log("调度器", f"收到 {kind} rid={req.rid} id={list(req.input_ids)}")
            elif kind == "AbortReq":
                log("调度器", f"收到 {kind} rid={req.rid}")

    def on_run(self, batch, *args, **kwargs):
        current_reqs[:] = batch.reqs
        kind = "prefill" if batch.forward_mode.is_extend() else "decode"
        rids = [req.rid for req in batch.reqs]
        if os.environ["SIM_TRACE_QUIET"] == "0":
            log("调度器", f"跑模型 {kind:<7} 这一批={rids}")

    def on_send(self, output, *args, **kwargs):
        if type(output).__name__ == "BatchTokenIDOutput":
            log("调度器", f"发出 BatchTokenIDOutput rids={output.rids}")

    def scripted_sample(self, logits_output, *args, **kwargs):
        # 按剧本给出下一个 token。剧本放在请求的 custom_params 里。
        ids = []
        for req in current_reqs:
            script = (req.sampling_params.custom_params or {}).get("script", [1])
            ids.append(script[len(req.output_ids) % len(script)])
        return torch.tensor(ids, dtype=torch.int64, device=self.device)

    wrap(Scheduler, "process_input_requests", before=on_input)
    wrap(Scheduler, "run_batch", before=on_run)
    wrap(
        Scheduler,
        "run_event_loop",
        before=lambda self: log("调度器", "已报告准备好，进入事件循环"),
    )
    wrap(SenderWrapper, "send_output", before=on_send)
    ModelRunner.sample = scripted_sample
    return run_scheduler_process(*args, **kwargs)


# ---------------------------------------------------------------- 反分词进程


def traced_detokenizer_process(*args, **kwargs):
    from sglang_simulator.simulation.sglang.hook_bootstrap import (
        install_simulator_hooks,
    )

    install_simulator_hooks()
    from sglang.srt.managers.detokenizer_manager import (
        DetokenizerManager,
        run_detokenizer_process,
    )
    from sglang.srt.managers.io_struct import row_output_ids

    log("反分词", f"进程启动 pid={os.getpid()}")

    def on_done(self, result, recv_obj):
        for i, rid in enumerate(recv_obj.rids):
            ids = list(row_output_ids(recv_obj, i))
            shown = ids if len(ids) <= 8 else f"共 {len(ids)} 个"
            log(
                "反分词", f"rid={rid} 新 id={shown} -> 新文字={result.output_strs[i]!r}"
            )

    wrap(DetokenizerManager, "handle_batch_token_id_out", after=on_done)
    return run_detokenizer_process(*args, **kwargs)


# ---------------------------------------------------------------- 准备假模型


def build_tokenizer(path: Path) -> None:
    """做一个按字节切分的小分词器。"好"字故意只合并前两个字节。"""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    vocab = {c: i for i, c in enumerate(sorted(byte_level.alphabet()))}
    merges = []

    def merge(text: str, size: int) -> None:
        # 把 text 的前 size 个字节合并成一个 token。
        chars = byte_level.pre_tokenize_str(text)[0][0]
        done = chars[0]
        for c in chars[1:size]:
            if (done, c) not in merges:
                merges.append((done, c))
            done += c
            vocab.setdefault(done, len(vocab))

    for char in "请说：你吗世界":
        merge(char, 3)
    merge("好", 2)
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tokenizer.pre_tokenizer = byte_level
    tokenizer.decoder = decoders.ByteLevel()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer).save_pretrained(path)


def prepare(work: Path) -> Path:
    """准备模型目录和模拟器配置，返回模型目录。"""
    model = work / "model"
    model.mkdir()
    config = (SIM / "test/assets/qwen3-8b/config.json").read_text()
    (model / "config.json").write_text(config)
    build_tokenizer(model)
    # 时间表：无论什么样的一批请求，都睡 STEP_SECONDS。
    (work / "table.json").write_text(json.dumps({"[[1, 1]]": STEP_SECONDS}))
    sim = json.loads((SIM / "examples/sim_configs/replay.json").read_text())
    sim["predictor"]["database_path"] = str(work / "table.json")
    (work / "sim.json").write_text(json.dumps(sim))
    return model


# ---------------------------------------------------------------- 主进程


def trace_main_process() -> None:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    def on_send(self, tokenized_obj, *args, **kwargs):
        log("主进程", f"发出 {type(tokenized_obj).__name__} rid={tokenized_obj.rid}")

    def on_output(self, recv_obj):
        if hasattr(recv_obj, "output_strs"):
            log("主进程", f"handle_loop 收到 {type(recv_obj).__name__} {recv_obj.rids}")

    wrap(TokenizerManager, "_send_one_request", before=on_send)
    wrap(TokenizerManager, "_handle_batch_output", before=on_output)


def scheduler_pid() -> int:
    """按进程名找到调度器，和 ps aux | grep sglang::scheduler 一样。"""
    import psutil

    for child in psutil.Process().children(recursive=True):
        if "sglang::scheduler" in " ".join(child.cmdline()):
            return child.pid
    raise RuntimeError("没有找到调度器进程")


async def ask(engine, rid, answer_ids, max_new_tokens=None, stream=True, on_chunk=None):
    """像用户一样发一条请求，并打印收到的每一段。"""
    result = await engine.async_generate(
        prompt=PROMPT,
        rid=rid,
        stream=stream,
        sampling_params={
            "max_new_tokens": max_new_tokens or len(answer_ids),
            "ignore_eos": True,
            "custom_params": {"script": answer_ids},
        },
    )
    if not stream:
        log("用户", f"{rid} 收到完整结果，共 {len(result['output_ids'])} 个 token")
        return
    async for chunk in result:
        reason = chunk["meta_info"]["finish_reason"]
        end = f"  结束原因={reason['type']}" if reason else ""
        log("用户", f"{rid} 看到 {chunk['text']!r}{end}")
        if on_chunk is not None:
            on_chunk(chunk)


async def run_scenario(engine, name: str) -> None:
    tokenizer = engine.tokenizer_manager.tokenizer
    answer = tokenizer.encode("你好吗")
    if name == "stream":
        log("说明", f"剧本：{answer} 会解码成 {tokenizer.decode(answer)!r}")
        await ask(engine, "A", answer)
    elif name == "two":
        first = asyncio.create_task(ask(engine, "A", answer * 2))
        await asyncio.sleep(STEP_SECONDS * 3.5)
        await asyncio.gather(first, ask(engine, "B", tokenizer.encode("世界")))
    elif name == "nonstream":
        await ask(engine, "A", answer, max_new_tokens=120, stream=False)
    elif name == "abort":

        def cancel(chunk):
            if chunk["text"] == "你好" and not chunk["meta_info"]["finish_reason"]:
                log("用户", "不想要了，调用 abort_request")
                engine.tokenizer_manager.abort_request(rid="A")

        await ask(engine, "A", answer * 5, on_chunk=cancel)
        left = len(engine.tokenizer_manager.rid_to_state)
        log("主进程", f"登记表里还剩 {left} 条")
    elif name == "crash":

        def kill(chunk):
            if chunk["text"] == "你好":
                pid = scheduler_pid()
                log("用户", f"执行 kill -9 {pid}（调度器）")
                os.kill(pid, signal.SIGKILL)

        await ask(engine, "A", answer * 200, on_chunk=kill)


def main() -> None:
    parser = argparse.ArgumentParser()
    names = ["startup", "stream", "two", "nonstream", "abort", "crash"]
    parser.add_argument("--scenario", choices=names, default="stream")
    args = parser.parse_args()

    os.environ["SIM_TRACE_T0"] = str(time.time())
    os.environ["SIM_TRACE_QUIET"] = "1" if args.scenario == "nonstream" else "0"
    os.environ["SGLANG_USE_CPU_ENGINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # BLOCKING：真的按预测时间睡眠，这样能看到真实的先后顺序。
    os.environ["SGLANG_SIMULATOR_OUTPUT_MODE"] = "BLOCKING"
    paths = [str(SIM / "src"), str(ROOT / "python")]
    sys.path[:0] = paths
    # 子进程也需要找到这两个目录。
    old = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + ([old] if old else []))

    with tempfile.TemporaryDirectory(prefix="sglang_stage1_") as tmp:
        work = Path(tmp)
        log("主进程", f"启动 pid={os.getpid()}")
        model = prepare(work)
        os.environ["SGLANG_SIMULATOR_CONFIG_PATH"] = str(work / "sim.json")
        os.environ["SGLANG_SIMULATOR_OUTPUT_DIR"] = str(work / "out")

        from sglang_simulator.compat import SIMULATOR_SERVER_ARG_OVERRIDES
        from sglang_simulator.simulation.sglang.engine import SGLangSimulationEngine

        class TracedEngine(SGLangSimulationEngine):
            run_scheduler_process_func = staticmethod(traced_scheduler_process)
            run_detokenizer_process_func = staticmethod(traced_detokenizer_process)

        trace_main_process()
        log("主进程", "导入完成，调用 Engine()")
        engine = TracedEngine(
            model_path=str(model),
            load_format="dummy",
            device="cpu",
            max_total_tokens=4096,
            log_level="error",
            **SIMULATOR_SERVER_ARG_OVERRIDES,
        )
        log("主进程", "Engine() 返回，可以接待用户了")
        try:
            engine.loop.run_until_complete(run_scenario(engine, args.scenario))
        finally:
            engine.shutdown()
            log("主进程", "已关闭")


if __name__ == "__main__":
    main()
