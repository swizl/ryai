#!/usr/bin/env python3
# 合成极小 LLaMA GGUF 夹具（D3 单步前向验收）
import math
import os
import random
import struct

根 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
测试 = os.path.join(根, "测试")
对齐 = 32


def 串(文本):
    字节 = 文本.encode("utf-8")
    return struct.pack("<Q", len(字节)) + 字节


def 元_字符串(键, 值):
    return 串(键) + struct.pack("<I", 8) + 串(值)


def 元_无符号32(键, 值):
    return 串(键) + struct.pack("<I", 4) + struct.pack("<I", 值)


def 元_浮点32(键, 值):
    return 串(键) + struct.pack("<I", 6) + struct.pack("<f", 值)


def 元_字符串数组(键, 表):
    体 = struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(表))
    for 项 in 表:
        体 += 串(项)
    return 串(键) + 体


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


嵌入维度 = 16
注意力头 = 4
头数KV = 2
头维 = 嵌入维度 // 注意力头
KV维度 = 头数KV * 头维
前馈维度 = 32
层数 = 2
词表大小 = 24
范数Eps = f32(1e-5)
Rope基 = 10000.0
记号 = [5, 1, 9]

随机 = random.Random(20261205)
张量列表 = []


def 造矩阵(名, 行宽, 行数):
    值 = [f32(随机.uniform(-0.4, 0.4)) for _ in range(行宽 * 行数)]
    张量列表.append((名, [行宽, 行数], 值))


def 造范数(名, 维度):
    值 = [f32(随机.uniform(0.8, 1.2)) for _ in range(维度)]
    张量列表.append((名, [维度], 值))


造矩阵("token_embd.weight", 嵌入维度, 词表大小)
造范数("output_norm.weight", 嵌入维度)
造矩阵("output.weight", 嵌入维度, 词表大小)
for 层 in range(层数):
    前缀 = "blk.%d." % 层
    造范数(前缀 + "attn_norm.weight", 嵌入维度)
    造矩阵(前缀 + "attn_q.weight", 嵌入维度, 嵌入维度)
    造矩阵(前缀 + "attn_k.weight", 嵌入维度, KV维度)
    造矩阵(前缀 + "attn_v.weight", 嵌入维度, KV维度)
    造矩阵(前缀 + "attn_output.weight", 嵌入维度, 嵌入维度)
    造范数(前缀 + "ffn_norm.weight", 嵌入维度)
    造矩阵(前缀 + "ffn_gate.weight", 嵌入维度, 前馈维度)
    造矩阵(前缀 + "ffn_up.weight", 嵌入维度, 前馈维度)
    造矩阵(前缀 + "ffn_down.weight", 前馈维度, 嵌入维度)

张 = {}
for 名, 维表, 平铺 in 张量列表:
    行宽 = 维表[0]
    行数 = 维表[1] if len(维表) > 1 else 1
    张[名] = (行宽, 行数, 平铺)


def 矩阵乘(名, x):
    行宽, 行数, 平铺 = 张[名]
    out = []
    for o in range(行数):
        累 = 0.0
        for i in range(行宽):
            累 += x[i] * 平铺[o * 行宽 + i]
        out.append(f32(累))
    return out


def 范归一(名, x):
    行宽, _, 权 = 张[名]
    和 = 0.0
    for 值 in x:
        和 += 值 * 值
    逆 = 1.0 / math.sqrt(和 / 行宽 + 范数Eps)
    return [f32(值 * 逆 * w) for 值, w in zip(x, 权)]


def 旋转(vec, 头数, 位置):
    跨 = 头维 // 2
    for h in range(头数):
        for j in range(跨):
            频 = math.pow(Rope基, j * 2.0 / 头维)
            频 = 1.0 / 频
            角 = 位置 * 频
            c = math.cos(角)
            s = math.sin(角)
            道 = h * 头维 + j
            x0 = vec[道]
            x1 = vec[道 + 跨]
            vec[道] = f32(x0 * c - x1 * s)
            vec[道 + 跨] = f32(x0 * s + x1 * c)


def 注意力(查, 键, 值, t):
    out = [0.0] * (注意力头 * 头维)
    组 = 注意力头 // 头数KV
    缩放 = 1.0 / math.sqrt(头维)
    for h in range(注意力头):
        kvh = h // 组
        分双 = []
        分单 = []
        最大 = 0.0
        for tp in range(t + 1):
            点 = 0.0
            for d in range(头维):
                点 += 查[t][h * 头维 + d] * 键[tp][kvh * 头维 + d]
            点 = 点 * 缩放
            分双.append(点)
            分单.append(f32(点))
            if tp == 0:
                最大 = 点
            elif 点 > 最大:
                最大 = 点
        和 = 0.0
        权 = []
        for 点 in 分单:
            指数 = math.pow(2.718281828459045, 点 - 最大)
            和 += 指数
            权.append(指数)
        逆 = 1.0 / 和
        for d in range(头维):
            累 = 0.0
            for tp in range(t + 1):
                累 += (权[tp] * 逆) * 值[tp][kvh * 头维 + d]
            out[h * 头维 + d] = f32(累)
    return out


def 前向中间(记号表):
    总令牌 = len(记号表)
    隐 = [[0.0] * 嵌入维度 for _ in range(总令牌)]
    for t, tid in enumerate(记号表):
        for d in range(嵌入维度):
            隐[t][d] = 张["token_embd.weight"][2][tid * 嵌入维度 + d]
    for 层 in range(层数):
        前缀 = "blk.%d." % 层
        查 = []
        键 = []
        值 = []
        for t in range(总令牌):
            归 = 范归一(前缀 + "attn_norm.weight", 隐[t])
            查.append(矩阵乘(前缀 + "attn_q.weight", 归))
            键.append(矩阵乘(前缀 + "attn_k.weight", 归))
            值.append(矩阵乘(前缀 + "attn_v.weight", 归))
        for t in range(总令牌):
            旋转(查[t], 注意力头, t)
            旋转(键[t], 头数KV, t)
        for t in range(总令牌):
            注 = 注意力(查, 键, 值, t)
            归 = 矩阵乘(前缀 + "attn_output.weight", 注)
            隐[t] = [f32(隐[t][i] + 归[i]) for i in range(嵌入维度)]
        for t in range(总令牌):
            归 = 范归一(前缀 + "ffn_norm.weight", 隐[t])
            门 = 矩阵乘(前缀 + "ffn_gate.weight", 归)
            升 = 矩阵乘(前缀 + "ffn_up.weight", 归)
            for i in range(前馈维度):
                g = 门[i]
                指数 = math.pow(2.718281828459045, 0.0 - g)
                指数 = 1.0 + 指数
                升[i] = f32(g / 指数 * 升[i])
            投 = 矩阵乘(前缀 + "ffn_down.weight", 升)
            隐[t] = [f32(隐[t][i] + 投[i]) for i in range(嵌入维度)]
    末 = 范归一("output_norm.weight", 隐[总令牌 - 1])
    return 矩阵乘("output.weight", 末)


def 前向(记号表):
    return 前向中间(记号表)


def 写文件(文件名="前向.gguf", eos=-1):
    os.makedirs(测试, exist_ok=True)
    词表 = ["t%d" % i for i in range(词表大小)]
    元数据项 = [
        元_字符串("general.architecture", "llama"),
        元_字符串("general.name", "ryai-forward-toy"),
        元_无符号32("general.file_type", 0),
        元_无符号32("general.alignment", 对齐),
        元_字符串("tokenizer.ggml.model", "llama"),
        元_字符串数组("tokenizer.ggml.tokens", 词表),
        元_无符号32("llama.block_count", 层数),
        元_无符号32("llama.embedding_length", 嵌入维度),
        元_无符号32("llama.attention.head_count", 注意力头),
        元_无符号32("llama.attention.head_count_kv", 头数KV),
        元_无符号32("llama.feed_forward_length", 前馈维度),
        元_浮点32("llama.attention.layer_norm_rms_epsilon", 范数Eps),
        元_浮点32("llama.rope.freq_base", Rope基),
    ]
    # eos >= 0 时追加 eos_token_id，供 D4 生成停止分支验收。
    if eos >= 0:
        元数据项.append(元_无符号32("tokenizer.ggml.eos_token_id", eos))
    元数据 = b"".join(元数据项)
    头 = (b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(张量列表))
          + struct.pack("<Q", len(元数据项)))
    信息 = b""
    偏移 = 0
    数据块 = []
    for 名, 维表, 平铺 in 张量列表:
        数据 = b"".join(struct.pack("<f", v) for v in 平铺)
        信息 += 串(名) + struct.pack("<I", len(维表))
        for 维 in 维表:
            信息 += struct.pack("<Q", 维)
        信息 += struct.pack("<I", 0) + struct.pack("<Q", 偏移)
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
    模型路径 = os.path.join(测试, 文件名)
    with open(模型路径, "wb") as 文件:
        文件.write(文件体)
    对数 = 前向(记号)
    with open(os.path.join(测试, "前向_记号.txt"), "w", encoding="utf-8", newline="\n") as 文件:
        文件.write("\n".join(str(x) for x in 记号) + "\n")
    with open(os.path.join(测试, "前向_期望.txt"), "w", encoding="utf-8", newline="\n") as 文件:
        文件.write("\n".join(format(v, ".17g") for v in 对数) + "\n")
    print("已生成 %s (%d 字节)，数据区起 %d，张量 %d，元数据 %d"
          % (模型路径, len(文件体), 数据区起, len(张量列表), len(元数据项)))
    print("最后一次前向 logits 前 4 个: %s" % ", ".join(format(v, ".6g") for v in 对数[:4]))
    return 对数


if __name__ == "__main__":
    对数 = 写文件()
    # 贪心首 token = 最大 logits（平局取小索引），与日月排序后取第一个一致。
    贪心 = max(range(len(对数)), key=lambda i: 对数[i])
    写文件("前向_eos.gguf", 贪心)
    print("EOS 夹具: 前向_eos.gguf，eos_token_id = t%d" % 贪心)
