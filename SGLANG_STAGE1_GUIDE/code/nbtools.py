"""教程笔记本用的小工具：检查练习、运行演示。"""

import asyncio
import importlib.util
import inspect
import os
import subprocess
import sys
import threading
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RECORDED = HERE / "sim_output"


def check(func):
    """检查练习。用法：在检查函数上方写 @check，它会马上运行。"""
    problem = []

    def run():
        try:
            if inspect.iscoroutinefunction(func):
                # 协程最多等 5 秒，防止没被叫醒的协程让笔记本卡住。
                asyncio.run(asyncio.wait_for(func(), timeout=5))
            else:
                func()
        except BaseException as error:  # noqa: BLE001
            problem.append(error)

    # 放在单独的线程里：笔记本自己已经占用了当前线程的事件循环。
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=10)

    name = func.__name__
    if thread.is_alive():
        print(f"❌ {name}：运行超过 10 秒，可能有死循环")
    elif not problem:
        print(f"✅ {name}：通过")
    elif isinstance(problem[0], NameError) and "____" in str(problem[0]):
        print(f"✏️ {name}：还有 ____ 没有填")
    elif isinstance(problem[0], AssertionError):
        print(f"❌ {name}：{problem[0] or '结果不对'}")
    elif isinstance(problem[0], (asyncio.TimeoutError, TimeoutError)):
        print(f"❌ {name}：等了太久，可能有协程一直没有被叫醒")
    else:
        print(f"❌ {name}：代码出错了")
        lines = traceback.format_exception(problem[0])
        print("".join(lines[-3:]))
    return func


def run_script(name: str, *args: str) -> None:
    """运行 code/ 目录下的小程序，并显示输出。"""
    done = subprocess.run(
        [sys.executable, str(HERE / name), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
    )
    print(done.stdout)


def _missing_packages() -> list:
    needed = ["torch", "transformers", "zmq", "msgspec", "fastapi", "sklearn"]
    return [name for name in needed if importlib.util.find_spec(name) is None]


def _interesting(line: str) -> bool:
    return line.startswith("▶") or "Subprocess " in line or "SIGQUIT" in line


def run_sim(scenario: str, record: bool = False) -> None:
    """用模拟器运行真实的 SGLang（约 40 秒）。没装依赖时，显示事先录好的输出。"""
    saved = RECORDED / f"{scenario}.txt"
    missing = _missing_packages()
    if missing:
        print(f"没有安装 {', '.join(missing)}，下面是事先录好的输出。")
        print("想自己运行，请看 README.md 的“安装模拟器”。\n")
        print(saved.read_text(encoding="utf-8"))
        return

    done = subprocess.run(
        [sys.executable, str(HERE / "sim_trace.py"), "--scenario", scenario],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        cwd=ROOT,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        timeout=300,
    )
    text = "\n".join(line for line in done.stdout.splitlines() if _interesting(line))
    text += f"\n（主进程退出码：{done.returncode}）"
    # crash 场景里，主进程就应该被杀死。
    if done.returncode != 0 and scenario != "crash":
        print("运行失败，最后的日志：\n" + done.stdout[-3000:])
        return
    print(text)
    if record:
        RECORDED.mkdir(exist_ok=True)
        saved.write_text(text + "\n", encoding="utf-8")
