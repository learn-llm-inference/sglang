"""迷你版 SGLang：只保留阶段 1 的骨架，不需要 GPU，也不需要安装任何包。

    python mini_sglang.py                   正常运行
    python mini_sglang.py --blocking-recv   故意写错：调度器收消息时停下来等

类名和函数名尽量和真实源码一致，方便对照。和真实源码的区别：
  * 用 multiprocessing.Queue 代替 ZMQ
  * "模型"只是把输入的字倒着输出，每步 0.05 秒
  * 没有真正的调度，所有请求永远在同一批里
"""

import argparse
import asyncio
import multiprocessing as mp
import os
import queue
import sys
import time

START = time.perf_counter()  # 用 fork 启动子进程，所以各进程共用这个起点


def log(who, msg):
    # 一次写完整行，避免两个进程的输出混在同一行里
    line = f"[{time.perf_counter() - START:5.2f}s] {who:<12} {msg}\n"
    os.write(sys.stdout.fileno(), line.encode())


# ---------------------------------------------------------------- 调度器进程
def run_scheduler_process(rank, to_scheduler, bcast, to_detok, ready, blocking):
    is_io_rank = rank == 0  # 对应 is_scheduler_io_rank()
    running = []  # 每条是 [rid, 还没输出的 token id]
    time.sleep(0.3)  # 假装在加载模型
    ready.send({"status": "ready"})

    while True:  # 对应 event_loop_normal
        # 1. 收消息：只有 rank 0 从主进程收，对应 _pull_raw_reqs
        reqs = []
        if is_io_rank:
            if blocking:  # 错误写法：没有新请求就停在这里等
                try:
                    reqs.append(to_scheduler.get(timeout=0.5))
                except queue.Empty:
                    pass
            while True:
                try:
                    reqs.append(to_scheduler.get_nowait())
                except queue.Empty:
                    break
            bcast.put(reqs)  # 2. 广播给 rank 1，对应 _broadcast_reqs_across_ranks
        else:
            reqs = bcast.get()  # 每一步都要对上，哪怕是空列表

        # 3. 处理消息，对应 process_input_requests
        for kind, rid, ids in reqs:
            if kind == "shutdown":
                return
            running.append([rid, list(reversed(ids))])
            log(f"scheduler{rank}", f"收到 {rid}，输入 {len(ids)} 个 token")

        if not running:
            time.sleep(0.001)
            continue

        # 4. 跑一步"模型"：每条请求得到一个 token，对应 run_batch
        time.sleep(0.05)
        rids, output_ids, finished = [], [], []
        for item in running:
            rids.append(item[0])
            output_ids.append(item[1].pop(0))
            finished.append(not item[1])
        running = [r for r in running if r[1]]

        # 5. 发结果：rank 1 算出了一样的结果，但不发，对应 SenderWrapper(None)
        if is_io_rank:
            to_detok.put((rids, output_ids, finished))


# ------------------------------------------------------------ 反分词进程
def run_detokenizer_process(to_detok, to_tokenizer):
    while True:  # 对应 DetokenizerManager.event_loop
        msg = to_detok.get()  # 这里可以停下来等：没有消息就真的没事做
        if msg is None:
            to_tokenizer.put(None)
            return
        rids, output_ids, finished = msg
        to_tokenizer.put((rids, [chr(i) for i in output_ids], finished))


# ---------------------------------------------------------------- 主进程
class ReqState:
    def __init__(self):
        self.out_list = []
        self.finished = False
        self.event = asyncio.Event()
        self.text = ""


class TokenizerManager:
    def __init__(self, to_scheduler, to_tokenizer):
        self.to_scheduler = to_scheduler
        self.to_tokenizer = to_tokenizer
        self.rid_to_state = {}
        self.loop_task = None

    def auto_create_handle_loop(self):
        if self.loop_task is None:
            self.loop_task = asyncio.create_task(self.handle_loop())

    async def generate_request(self, rid, text):
        self.auto_create_handle_loop()
        state = self.rid_to_state[rid] = ReqState()  # 先登记，再发送
        ids = [ord(c) for c in text]  # 假装分词
        self.to_scheduler.put(("generate", rid, ids))
        log("tokenizer", f"发出 {rid}")

        while True:  # 对应 _stream_one_response
            await state.event.wait()  # 只有这条协程睡觉，别的照常运行
            out = state.out_list[-1]
            state.out_list = []
            finished = state.finished
            state.event.clear()
            yield out
            if finished:
                return

    async def handle_loop(self):
        loop = asyncio.get_running_loop()
        while True:
            # mp.Queue 不支持 await，所以放进线程里等；真实源码用的是 zmq.asyncio
            msg = await loop.run_in_executor(None, self.to_tokenizer.get)
            if msg is None:
                return
            for rid, text, finished in zip(*msg):  # 对应 _handle_batch_output
                state = self.rid_to_state[rid]
                state.text += text
                state.finished = finished
                if finished:
                    del self.rid_to_state[rid]
                state.out_list.append(state.text)
                state.event.set()  # 叫醒等这条请求的协程


# ---------------------------------------------------------------- 使用者
async def client(tm, rid, text, delay):
    await asyncio.sleep(delay)
    async for out in tm.generate_request(rid, text):
        log(f"client-{rid}", out)


async def run_clients(tm):
    await asyncio.gather(
        client(tm, "A", "界世好你", 0.0),
        client(tm, "B", "olleh", 0.12),  # A 生成到一半时 B 才来
    )
    tm.to_tokenizer.put(None)
    await tm.loop_task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocking-recv", action="store_true")
    args = parser.parse_args()
    ctx = mp.get_context("fork")
    to_scheduler, to_detok, to_tokenizer, bcast = (ctx.Queue() for _ in range(4))

    # 对应 Engine._launch_subprocesses
    procs, pipes = [], []
    for rank in range(2):
        reader, writer = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=run_scheduler_process,
            args=(rank, to_scheduler, bcast, to_detok, writer, args.blocking_recv),
        )
        proc.start()
        procs.append(proc)
        pipes.append(reader)
    detok = ctx.Process(target=run_detokenizer_process, args=(to_detok, to_tokenizer))
    detok.start()
    tm = TokenizerManager(to_scheduler, to_tokenizer)
    for reader in pipes:  # 对应 wait_for_ready
        assert reader.recv()["status"] == "ready"
    log("main", "两个调度器都准备好了")

    asyncio.run(run_clients(tm))

    to_scheduler.put(("shutdown", None, None))  # 对应 ShutdownReq
    to_detok.put(None)
    for proc in procs + [detok]:
        proc.join()
    log("main", "所有子进程都退出了")


if __name__ == "__main__":
    main()
