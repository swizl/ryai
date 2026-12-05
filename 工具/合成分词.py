#!/usr/bin/env python3
# 合成分词器 GGUF 夹具（D2 验收）
#
# 生成：
#   测试/分词_llama.gguf   SentencePiece（model=llama）：tokens/scores/token_type/特殊 id
#   测试/分词_qwen.gguf    byte-level BPE（model=gpt2）：256 字节基表 + merges + 特殊 token
#   测试/语料_llama.txt    120 行可往返文本
#   测试/语料_qwen.txt     120 行可往返文本
#   测试/期望_llama.txt    每行空格分隔的期望 token id
#   测试/期望_qwen.txt
#
# 期望值由本脚本按与 源/分词.心 完全相同的算法独立计算，用于逐 token 对拍。
# 用法：python 工具/合成分词.py

import os
import struct

根 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
测试 = os.path.join(根, "测试")
os.makedirs(测试, exist_ok=True)
对齐 = 32


# ==================== GGUF v3 写盘 ====================

def 串(文本):
    字节 = 文本.encode("utf-8")
    return struct.pack("<Q", len(字节)) + 字节


def kv标量(键, 类型码, 体):
    return 串(键) + struct.pack("<I", 类型码) + 体


def kv串(键, 值):
    return kv标量(键, 8, 串(值))


def kv无符号(键, 值):
    return kv标量(键, 4, struct.pack("<I", 值))


def kv布尔(键, 值):
    return kv标量(键, 7, bytes([1 if 值 else 0]))


def kv串数组(键, 表):
    体 = struct.pack("<I", 8) + struct.pack("<Q", len(表))
    for 项 in 表:
        体 += 串(项)
    return kv标量(键, 9, 体)


def kv整数数组(键, 表):
    体 = struct.pack("<I", 5) + struct.pack("<Q", len(表))
    for 项 in 表:
        体 += struct.pack("<i", 项)
    return kv标量(键, 9, 体)


def kv浮点数组(键, 表):
    体 = struct.pack("<I", 6) + struct.pack("<Q", len(表))
    for 项 in 表:
        体 += struct.pack("<f", 项)
    return kv标量(键, 9, 体)


def 写GGUF(路径, 元数据):
    头 = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(元数据))
    with open(路径, "wb") as 文件:
        文件.write(头 + b"".join(元数据))


# ==================== 字节映射（与 分词.心 一致） ====================

def 正映射(b):
    if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255:
        return b
    if b <= 32:
        return 256 + b
    if b <= 160:
        return 256 + 33 + (b - 127)
    return 323


def 反映射(码):
    if 33 <= 码 <= 126 or 161 <= 码 <= 172 or 174 <= 码 <= 255:
        return 码
    if 256 <= 码 <= 288:
        return 码 - 256
    if 289 <= 码 <= 322:
        return 码 - 289 + 127
    if 码 == 323:
        return 173
    return 0


# ==================== 词表一：SentencePiece（llama） ====================

llama词 = []
llama类 = []
llama分 = []


def 加词(词, 类=1, 分=0.0):
    llama词.append(词)
    llama类.append(类)
    llama分.append(分)


加词("<unk>", 2)
加词("<s>", 3)
加词("</s>", 3)
加词("▁", 1, -1.0)
for t in ["你好", "世界", "中文", "语言", "▁你", "▁好", "▁世", "▁界", "▁世界", "▁你好",
          "▁中文", "▁语言", "你", "好", "世", "界", "中", "文", "语", "言"]:
    加词(t, 1, -2.0)
for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
    加词(c, 1, -3.0)
for t in ["hello", "▁hello", "world", "▁world", "测试", "▁测试", "abc", "▁abc", "ab", "▁ab"]:
    加词(t, 1, -4.0)
for c in ".,!?:;'\"()[]{}-_+=/@#%&*":
    加词(c, 1, -5.0)
加词("<0x7E>", 6, -6.0)

llama表 = {词: i for i, 词 in enumerate(llama词)}

llama元 = [
    kv串("general.architecture", "llama"),
    kv串("general.name", "ryai-tokenizer-llama"),
    kv无符号("general.file_type", 0),
    kv无符号("general.alignment", 对齐),
    kv串("tokenizer.ggml.model", "llama"),
    kv串数组("tokenizer.ggml.tokens", llama词),
    kv浮点数组("tokenizer.ggml.scores", llama分),
    kv整数数组("tokenizer.ggml.token_type", llama类),
    kv串数组("tokenizer.ggml.merges", []),
    kv无符号("tokenizer.ggml.bos_token_id", 1),
    kv无符号("tokenizer.ggml.eos_token_id", 2),
    kv无符号("tokenizer.ggml.unknown_token_id", 0),
    kv布尔("tokenizer.ggml.add_bos_token", True),
    kv布尔("tokenizer.ggml.add_eos_token", False),
]
写GGUF(os.path.join(测试, "分词_llama.gguf"), llama元)


# ==================== 词表二：byte-level BPE（qwen） ====================

qwen词 = []
qwen类 = []
for b in range(256):
    qwen词.append(chr(正映射(b)))
    qwen类.append(1)


def 并加(词, 类=1):
    qwen词.append(词)
    qwen类.append(类)


for t in ["he", "ll", "hell", "hello", "Ġw", "Ġwo", "Ġwor", "Ġworl", "Ġworld"]:
    并加(t)
并加("<|endoftext|>", 3)
并加("<|im_start|>", 3)
并加("<|im_end|>", 3)

qwen表 = {词: i for i, 词 in enumerate(qwen词)}
qwen并 = []
for 左, 右 in [("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"),
               ("Ġ", "w"), ("Ġw", "o"), ("Ġwo", "r"), ("Ġwor", "l"), ("Ġworl", "d")]:
    qwen并.append(左 + " " + 右)
qwen并秩 = {项: i for i, 项 in enumerate(qwen并)}
qwenEos = qwen表["<|endoftext|>"]

qwen元 = [
    kv串("general.architecture", "qwen2"),
    kv串("general.name", "ryai-tokenizer-qwen"),
    kv无符号("general.file_type", 0),
    kv无符号("general.alignment", 对齐),
    kv串("tokenizer.ggml.model", "gpt2"),
    kv串数组("tokenizer.ggml.tokens", qwen词),
    kv浮点数组("tokenizer.ggml.scores", [0.0] * len(qwen词)),
    kv整数数组("tokenizer.ggml.token_type", qwen类),
    kv串数组("tokenizer.ggml.merges", qwen并),
    kv无符号("tokenizer.ggml.eos_token_id", qwenEos),
    kv布尔("tokenizer.ggml.add_bos_token", False),
    kv布尔("tokenizer.ggml.add_eos_token", False),
]
写GGUF(os.path.join(测试, "分词_qwen.gguf"), qwen元)


# ==================== 参考实现（与 分词.心 同算法） ====================

def 建特殊(词表, 类表):
    return [(词, i) for i, 词 in enumerate(词表) if 类表[i] in (2, 3, 4)]


def 分段(文本, 特殊):
    段 = []
    i = 0
    起 = 0
    长 = len(文本)
    while i < 长:
        最好长 = 0
        最好号 = -1
        for 词, 号 in 特殊:
            if 文本.startswith(词, i):
                片长 = len(词)
                if 片长 > 最好长:
                    最好长 = 片长
                    最好号 = 号
        if 最好长 > 0:
            if i > 起:
                段.append((文本[起:i], -1))
            段.append((文本[i:i + 最好长], 最好号))
            i += 最好长
            起 = i
        else:
            i += 1
    if 长 > 起:
        段.append((文本[起:], -1))
    return 段


llama特殊 = 建特殊(llama词, llama类)


def spm编码(文本):
    ids = []
    首 = True
    for 段, 特 in 分段(文本, llama特殊):
        if 特 >= 0:
            ids.append(特)
            continue
        规范 = ("▁" if 首 else "") + 段.replace(" ", "▁")
        首 = False
        i = 0
        n = len(规范)
        while i < n:
            最好长 = 0
            最好号 = -1
            试长 = 1
            while 试长 <= 64 and i + 试长 <= n:
                候选 = 规范[i:i + 试长]
                号 = llama表.get(候选, -1)
                if 号 >= 0:
                    最好长 = 试长
                    最好号 = 号
                试长 += 1
            if 最好长 > 0:
                ids.append(最好号)
                i += 最好长
            else:
                for b in 规范[i].encode("utf-8"):
                    名 = "<0x%02X>" % b
                    号 = llama表.get(名, -1)
                    if 号 >= 0:
                        ids.append(号)
                    else:
                        号 = llama表.get("<unk>", -1)
                        if 号 >= 0:
                            ids.append(号)
                i += 1
    return ids


def 十六进制值(ch):
    if "0" <= ch <= "9":
        return ord(ch) - 48
    if "a" <= ch <= "f":
        return ord(ch) - 87
    if "A" <= ch <= "F":
        return ord(ch) - 55
    return 16


def spm解码(ids):
    字节 = bytearray()
    首 = True
    for 号 in ids:
        if llama类[号] in (2, 3, 4, 5):
            continue
        片 = llama词[号]
        if 片 == "":
            continue
        已处理 = False
        if len(片) == 6 and 片[0] == "<" and 片[1] == "0" and 片[2] == "x" and 片[5] == ">":
            高 = 十六进制值(片[3])
            低 = 十六进制值(片[4])
            if 高 < 16 and 低 < 16:
                字节.append(高 * 16 + 低)
                已处理 = True
        if not 已处理:
            for j, ch in enumerate(片):
                cp = ord(ch)
                if 首 and j == 0 and cp == 9601:
                    continue
                if cp == 9601:
                    字节.append(32)
                else:
                    字节.extend(ch.encode("utf-8"))
        首 = False
    return 字节.decode("utf-8", errors="replace")


def 是空白(cp):
    return cp in (32, 9, 10, 13)


def 是数字(cp):
    return 48 <= cp <= 57


def 是字母(cp):
    return 65 <= cp <= 90 or 97 <= cp <= 122 or cp >= 128


def 片段止(s, 起):
    长 = len(s)
    结果 = 起 + 1
    if 结果 > 长:
        结果 = 长
    if 起 < 长:
        首 = ord(s[起])
        首空 = 是空白(首)
        首字 = 是字母(首)
        首数 = 是数字(首)
        次空 = 0
        次字 = 0
        次数 = 0
        次他 = 0
        if 起 + 1 < 长:
            次 = ord(s[起 + 1])
            次空 = 是空白(次)
            次字 = 是字母(次)
            次数 = 是数字(次)
            次他 = 1 if not (次空 or 次字 or 次数) else 0
        if 首空 and 次字:
            结果 = 起 + 2
            while 结果 < 长 and 是字母(ord(s[结果])):
                结果 += 1
        elif 首空 and 次数:
            结果 = 起 + 2
        elif 首空 and 次他:
            结果 = 起 + 2
            while 结果 < 长:
                cp = ord(s[结果])
                if 是空白(cp) or 是字母(cp) or 是数字(cp):
                    break
                结果 += 1
        elif 首字:
            while 结果 < 长 and 是字母(ord(s[结果])):
                结果 += 1
        elif 首数:
            pass
        elif 首空:
            while 结果 < 长 and 是空白(ord(s[结果])):
                结果 += 1
        else:
            while 结果 < 长:
                cp = ord(s[结果])
                if 是空白(cp) or 是字母(cp) or 是数字(cp):
                    break
                结果 += 1
    return 结果


def bpe片段(段):
    符号 = []
    符号值 = []
    for ch in 段:
        for b in ch.encode("utf-8"):
            s = chr(正映射(b))
            符号.append(s)
            号 = qwen表.get(s, -1)
            if 号 < 0:
                号 = qwen表.get("<unk>", -1)
                if 号 < 0:
                    号 = 0
            符号值.append(号)
    停 = True
    while 停:
        个数 = len(符号)
        最位 = -1
        最秩 = 0
        最值 = 0
        j = 0
        while j + 1 < 个数:
            左 = 符号[j]
            右 = 符号[j + 1]
            键 = 左 + " " + 右
            秩 = qwen并秩.get(键, -1)
            if 秩 >= 0:
                if 最位 < 0 or 秩 < 最秩:
                    新串 = 左 + 右
                    值 = qwen表.get(新串, -1)
                    if 值 >= 0:
                        最位 = j
                        最秩 = 秩
                        最值 = 值
            j += 1
        if 最位 >= 0:
            新串 = 符号[最位] + 符号[最位 + 1]
            符号[最位] = 新串
            del 符号[最位 + 1]
            符号值[最位] = 最值
            del 符号值[最位 + 1]
        else:
            停 = False
    return 符号值


qwen特殊 = 建特殊(qwen词, qwen类)


def bpe编码(文本):
    ids = []
    for 段, 特 in 分段(文本, qwen特殊):
        if 特 >= 0:
            ids.append(特)
            continue
        长 = len(段)
        起 = 0
        while 起 < 长:
            止 = 片段止(段, 起)
            if 止 <= 起:
                止 = 起 + 1
            ids.extend(bpe片段(段[起:止]))
            起 = 止
    return ids


def bpe解码(ids):
    字节 = bytearray()
    for 号 in ids:
        if qwen类[号] in (2, 3, 4, 5):
            continue
        片 = qwen词[号]
        if 片 == "":
            continue
        for ch in 片:
            字节.append(反映射(ord(ch)))
    return 字节.decode("utf-8", errors="replace")


# ==================== 语料 ====================

llama组件 = ["你好", "世界", "中文", "语言", "hello", "world", "abc", "ab", "a", "b", "c",
             "x", "y", "z", "测试", "0123456789", "123", "456", "~", "!", "?", "."]
qwen组件 = ["hello", "world", " hello", "hello world", "你好", "世界", "你好世界", "中文 语言",
            "123", "3.14", "!?", "...", "😀", "🎉", "CPU", "Qwen2", "a b c", "  spaces  ",
            "混合English中文", "符号~!@#"]
分隔 = ["", " ", "  "]


def 造语料(组件, 条数=120):
    行 = []
    k = 0
    while len(行) < 条数:
        a = 组件[k % len(组件)]
        b = 组件[(k * 7 + 3) % len(组件)]
        c = 组件[(k * 13 + 5) % len(组件)]
        s = a + 分隔[k % len(分隔)] + b
        if k % 3 == 0:
            s += 分隔[(k + 1) % len(分隔)] + c
        if not s.strip():
            s = a
        行.append(s)
        k += 1
    return 行


def 写行(路径, 行):
    with open(路径, "w", encoding="utf-8", newline="\n") as 文件:
        文件.write("\n".join(行) + "\n")


llama语料 = 造语料(llama组件)
qwen语料 = 造语料(qwen组件)

for 文 in llama语料:
    号 = spm编码(文)
    assert spm解码(号) == 文, ("llama 往返失败", 文, 号, spm解码(号))
for 文 in qwen语料:
    号 = bpe编码(文)
    assert bpe解码(号) == 文, ("qwen 往返失败", 文, 号, bpe解码(号))

llama特殊号 = spm编码("<s>你好</s>")
assert llama特殊号[0] == 1 and llama特殊号[-1] == 2, llama特殊号
assert spm解码(llama特殊号) == "你好", spm解码(llama特殊号)
qwen特殊号 = bpe编码("<|im_start|>hello<|im_end|>")
assert qwen特殊号[0] == qwen表["<|im_start|>"], qwen特殊号
assert qwen特殊号[-1] == qwen表["<|im_end|>"], qwen特殊号
assert bpe解码(qwen特殊号) == "hello", bpe解码(qwen特殊号)

写行(os.path.join(测试, "语料_llama.txt"), llama语料)
写行(os.path.join(测试, "语料_qwen.txt"), qwen语料)
写行(os.path.join(测试, "期望_llama.txt"), [" ".join(map(str, spm编码(文))) for 文 in llama语料])
写行(os.path.join(测试, "期望_qwen.txt"), [" ".join(map(str, bpe编码(文))) for 文 in qwen语料])

print("已生成分词夹具：llama 词表 %d / qwen 词表 %d / 语料各 %d 行" % (len(llama词), len(qwen词), len(llama语料)))
