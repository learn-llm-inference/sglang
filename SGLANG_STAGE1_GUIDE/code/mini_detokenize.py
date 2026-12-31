"""增量反分词的最小演示，不需要安装任何包。

    python mini_detokenize.py

step() 照着 incremental_detokenize.py 里 DetokenizeState.step 的默认路径写，
只去掉了停止词处理。词表是为演示编的：把一个字的 UTF-8 字节拆给两个 token。
"""

VOCAB = {
    1: "请说：".encode(),  # prompt
    2: "你".encode(),
    3: "好".encode()[:2],  # "好"的前 2 个字节
    4: "好".encode()[2:],  # "好"的第 3 个字节
    5: "吗".encode(),
}


def decode(ids):
    # 字节不完整时，Python 会用 � 代替，和真实分词器的表现一样
    return b"".join(VOCAB[i] for i in ids).decode("utf-8", errors="replace")


def is_chinese(char):
    return "\u4e00" <= char <= "\u9fff"


def find_printable_text(text):
    if text.endswith("\n"):
        return text
    if len(text) > 0 and is_chinese(text[-1]):
        return text
    if len(text) > 1 and is_chinese(text[-2]):
        return text[:-1]
    return text[: text.rfind(" ") + 1]


class State:
    def __init__(self, prompt_ids):
        self.ids = list(prompt_ids)
        self.surr = 0  # 从这里开始解码，当作上下文
        self.read = len(prompt_ids)  # 这之前的内容已经确定
        self.decoded_len = 0  # 已经确定的文本长度
        self.sent = 0  # 已经发给用户的文本长度

    def step(self, new_ids):
        self.ids += new_ids
        surr_text = decode(self.ids[self.surr : self.read])
        read_text = decode(self.ids[self.surr :])
        new_text = read_text[len(surr_text) :]
        pending = self.sent - self.decoded_len
        if new_text and not new_text.endswith("�"):
            self.decoded_len += len(new_text)
            self.surr, self.read = self.read, len(self.ids)
            self.sent = self.decoded_len
            out = new_text[pending:]
        else:
            printable = find_printable_text(new_text)
            self.sent = self.decoded_len + len(printable)
            out = printable[pending:]
        print(
            f"新 id={new_ids}  surr_text={surr_text!r}  read_text={read_text!r}  "
            f"-> 发出 {out!r}，surr={self.surr} read={self.read}"
        )
        return out


if __name__ == "__main__":
    print("错误做法，每个 id 单独解码：", "".join(decode([i]) for i in [2, 3, 4, 5]))
    state = State(prompt_ids=[1])
    text = "".join(state.step(ids) for ids in ([2, 3], [4], [5]))
    print("增量解码拼起来：", text)
