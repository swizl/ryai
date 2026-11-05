#!/usr/bin/env python3
# 合成最小 GGUF v3 玩具模型（D1 验收夹具）
#
# 三个张量覆盖 F32 / Q8_0 / Q4_0，元数据覆盖通用字段与 llama.* 架构字段、
# tokenizer.ggml.tokens 字符串数组。期望输出（info / dump）同批生成，
# 数值由本脚本按 GGUF 规范独立计算，用于对拍 日月 侧解析与反量化。
#
# 用法：python 工具/合成gguf.py

import os
import struct

根 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
测试目录 = os.path.join(根, "测试")
os.makedirs(测试目录, exist_ok=True)
模型路径 = os.path.join(测试目录, "玩具.gguf")

对齐 = 32


def 串(文本):
    字节 = 文本.encode("utf-8")
    return struct.pack("<Q", len(字节)) + 字节


def 元_字符串(键, 值):
    return 串(键) + struct.pack("<I", 8) + 串(值)


def 元_无符号32(键, 值):
    return 串(键) + struct.pack("<I", 4) + struct.pack("<I", 值)


def 元_字符串数组(键, 值表):
    体 = struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(值表))
    for 项 in 值表:
        体 += 串(项)
    return 串(键) + 体


词表 = ["<unk>", "<s>", "</s>"] + ["t%d" % i for i in range(29)]

元数据 = b"".join([
    元_字符串("general.architecture", "llama"),
    元_字符串("general.name", "ryai-toy"),
    元_无符号32("general.file_type", 2),
    元_无符号32("general.alignment", 对齐),
    元_字符串("tokenizer.ggml.model", "llama"),
    元_字符串数组("tokenizer.ggml.tokens", 词表),
    元_无符号32("llama.block_count", 2),
    元_无符号32("llama.embedding_length", 64),
    元_无符号32("llama.attention.head_count", 4),
    元_无符号32("llama.feed_forward_length", 128),
])

# ---- 张量数据 ----
f32值 = [i * 0.25 - 5.0 for i in range(256)]
f32数据 = b"".join(struct.pack("<f", 值) for 值 in f32值)

q8块 = []
for 块 in range(4):
    q8块.append(struct.pack("<e", 0.03125))
    q8块.append(struct.pack("<32b", *[((j % 32) - 16) for j in range(32)]))
q8数据 = b"".join(q8块)

q4块 = []
for 块 in range(2):
    q4块.append(struct.pack("<e", 0.0625))
    字节 = 0
    列 = []
    for j in range(16):
        低 = (j % 16) - 8 + 8
        高 = ((j + 16) % 16) - 8 + 8
        列.append((高 << 4) | 低)
    q4块.append(bytes(列))
q4数据 = b"".join(q4块)

张量表 = [
    ("token_embd.weight", [64, 4], 0, f32数据),
    ("blk.0.attn_q.weight", [64, 2], 8, q8数据),
    ("blk.1.ffn_down.weight", [64, 1], 2, q4数据),
]

# ---- 组装 ----
头 = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(张量表)) + struct.pack("<Q", len(元数据) and 10)
头 = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(张量表)) + struct.pack("<Q", 10)

信息 = b""
偏移 = 0
数据块 = []
for 名称, 维表, 类型码, 数据 in 张量表:
    信息 += 串(名称) + struct.pack("<I", len(维表))
    for 维 in 维表:
        信息 += struct.pack("<Q", 维)
    信息 += struct.pack("<I", 类型码) + struct.pack("<Q", 偏移)
    数据块.append((偏移, 数据))
    偏移 = (偏移 + len(数据) + 对齐 - 1) // 对齐 * 对齐

前部 = 头 + 元数据 + 信息
数据区起 = (len(前部) + 对齐 - 1) // 对齐 * 对齐
文件体 = 前部 + b"\x00" * (数据区起 - len(前部))
for 起点, 数据 in 数据块:
    需要 = 起点 - (len(文件体) - 数据区起)
    if 需要 > 0:
        文件体 += b"\x00" * 需要
    文件体 += 数据
with open(模型路径, "wb") as 文件:
    文件.write(文件体)


def 格(值):
    return format(值, ".6g")


# ---- 期望输出 ----
info = []
info.append("=== GGUF ===")
info.append("文件: 测试/玩具.gguf")
info.append("版本: 3")
info.append("张量数: 3")
info.append("元数据数: 10")
info.append("架构: llama")
info.append("名称: ryai-toy")
info.append("层数: 2")
info.append("嵌入维度: 64")
info.append("注意力头: 4")
info.append("前馈维度: 128")
info.append("词表: 32")
info.append("分词器: llama")
info.append("量化: Q4_0")
info.append("对齐: 32")
info.append("数据区起: %d" % 数据区起)
info.append("张量类型: F32=1 F16=0 Q8_0=1 Q4_0=1 其他=0")
with open(os.path.join(测试目录, "期望_info.txt"), "w", encoding="utf-8", newline="\n") as 文件:
    文件.write("\n".join(info) + "\n")

# dump 期望：按各自反量化公式独立计算
f32前8 = f32值[0:8]
q8前8 = [0.03125 * (((j % 32) - 16)) for j in range(8)]
q4前8 = [0.0625 * (((j % 16) - 8)) for j in range(8)]

def dump文本(序号, 名称, 元素数, 类型名, 值表):
    行 = ["张量[%d] %s 元素=%d 类型=%s" % (序号, 名称, 元素数, 类型名)]
    for i, 值 in enumerate(值表):
        行.append("索引 %d = %s" % (i, 格(值)))
    return "\n".join(行) + "\n"

with open(os.path.join(测试目录, "期望_token.txt"), "w", encoding="utf-8", newline="\n") as 文件:
    文件.write(dump文本(0, "token_embd.weight", 256, "F32", f32前8))
with open(os.path.join(测试目录, "期望_q8.txt"), "w", encoding="utf-8", newline="\n") as 文件:
    文件.write(dump文本(1, "blk.0.attn_q.weight", 128, "Q8_0", q8前8))
with open(os.path.join(测试目录, "期望_q4.txt"), "w", encoding="utf-8", newline="\n") as 文件:
    文件.write(dump文本(2, "blk.1.ffn_down.weight", 64, "Q4_0", q4前8))

print("已生成 %s (%d 字节)，数据区起 %d" % (模型路径, len(文件体), 数据区起))