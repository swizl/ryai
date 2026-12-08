#!/usr/bin/env python3
# 独立 Python 缓存前向参考：复用合成夹具权重，但不复用 Python 全序列前向函数。
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import 合成前向 as 模

张 = 模.张
头维 = 模.头维
注意力头 = 模.注意力头
头数KV = 模.头数KV
KV维度 = 模.KV维度
嵌入维度 = 模.嵌入维度
层数 = 模.层数
f32 = 模.f32


def 注意力(查, 键, 值, t):
    出 = [0.0] * 嵌入维度
    组 = 注意力头 // 头数KV
    缩放 = 1.0 / math.sqrt(头维)
    for h in range(注意力头):
        kvh = h // 组
        分 = []
        最大 = 0.0
        for tp in range(t + 1):
            点 = 0.0
            for d in range(头维):
                点 += 查[h * 头维 + d] * 键[tp * KV维度 + kvh * 头维 + d]
            点 = 点 * 缩放
            分.append(f32(点))
            if tp == 0:
                最大 = 点
            elif 点 > 最大:
                最大 = 点
        权 = [math.pow(2.718281828459045, 点 - 最大) for 点 in 分]
        和 = 0.0
        for w in 权:
            和 += w
        逆 = 1.0 / 和
        for d in range(头维):
            累 = 0.0
            for tp in range(t + 1):
                累 += (权[tp] * 逆) * 值[tp * KV维度 + kvh * 头维 + d]
            出[h * 头维 + d] = f32(累)
    return 出


缓存K = []
缓存V = []
隐 = None


def 处理(token):
    global 隐
    tid = token
    if 隐 is None:
        隐 = [张["token_embd.weight"][2][tid * 嵌入维度 + d] for d in range(嵌入维度)]
    else:
        # 缓存位置即当前 t；这里仅生成当前位置的激活。
        t = len(缓存K[0]) // KV维度
        隐 = [张["token_embd.weight"][2][tid * 嵌入维度 + d] for d in range(嵌入维度)]
    t = len(缓存K[0]) // KV维度
    for 层 in range(层数):
        前缀 = "blk.%d." % 层
        归 = 模.范归一(前缀 + "attn_norm.weight", 隐)
        查 = 模.矩阵乘(前缀 + "attn_q.weight", 归)
        键 = 模.矩阵乘(前缀 + "attn_k.weight", 归)
        值 = 模.矩阵乘(前缀 + "attn_v.weight", 归)
        模.旋转(查, 注意力头, t)
        模.旋转(键, 头数KV, t)
        缓存K[层].extend(键)
        缓存V[层].extend(值)
        注 = 注意力(查, 缓存K[层], 缓存V[层], t)
        归 = 模.矩阵乘(前缀 + "attn_output.weight", 注)
        隐 = [f32(隐[i] + 归[i]) for i in range(嵌入维度)]
        归 = 模.范归一(前缀 + "ffn_norm.weight", 隐)
        门 = 模.矩阵乘(前缀 + "ffn_gate.weight", 归)
        升 = 模.矩阵乘(前缀 + "ffn_up.weight", 归)
        for i in range(模.前馈维度):
            g = 门[i]
            指数 = 1.0 + math.pow(2.718281828459045, 0.0 - g)
            升[i] = f32(g / 指数 * 升[i])
        投 = 模.矩阵乘(前缀 + "ffn_down.weight", 升)
        隐 = [f32(隐[i] + 投[i]) for i in range(嵌入维度)]
    末 = 模.范归一("output_norm.weight", 隐)
    return 模.矩阵乘("output.weight", 末)


缓存K = [[] for _ in range(层数)]
缓存V = [[] for _ in range(层数)]
期望 = []
for token in 模.记号:
    期望.append(处理(token))

if len(sys.argv) != 2:
    raise SystemExit("用法: 缓存前向比对.py <输出文件>")
行表 = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace").splitlines()
最大误差 = 0.0
检查数 = 0
最差 = []


def 比对(名, 实, 参):
    global 最大误差, 检查数
    差 = abs(实 - 参)
    最差.append((差, 名, 实, 参))
    最大误差 = max(最大误差, 差)
    检查数 += 1
    return 差


for 步, 对数 in enumerate(期望):
    行号 = 行表.index("cached_step %d" % 步)
    if len(对数) != 模.词表大小:
        raise SystemExit("参考词表大小不一致")
    for i, 值 in enumerate(对数):
        比对("cached_step %d[%d]" % (步, i), float(行表[行号 + 1 + i]), 值)

# 完整前缀一次性预填充必须与增量处理最后一个 token 的独立参考一致。
行号 = 行表.index("cached_step %d" % len(模.记号))
for i, 值 in enumerate(期望[-1]):
    比对("cached_prefix[%d]" % i, float(行表[行号 + 1 + i]), 值)

缓存条目 = 0
行号 = 0
while 行号 < len(行表):
    行 = 行表[行号]
    if 行.startswith("kv K ") or 行.startswith("kv V "):
        _, 类, 层 = 行.split()
        if 行号 + 2 >= len(行表):
            raise SystemExit("K/V 输出被截断")
        层 = int(层)
        扁 = int(行表[行号 + 1])
        实 = float(行表[行号 + 2])
        # 输出为 KV头×位置×头维逻辑索引，Python 参考为 位置×KV头×头维。
        每头 = 头维 * len(模.记号)
        kvh = 扁 // 每头
        余 = 扁 % 每头
        位置 = 余 // 头维
        维内 = 余 % 头维
        参考位置 = 位置 * KV维度 + kvh * 头维 + 维内
        参考 = (缓存K if 类 == "K" else 缓存V)[层][参考位置]
        比对("kv %s %d %d" % (类, 层, 扁), 实, 参考)
        缓存条目 += 1
        行号 += 3
    else:
        行号 += 1
期望数 = (len(模.记号) + 1) * 模.词表大小 + 2 * 层数 * KV维度 * len(模.记号)
print("缓存前向检查 %d 项，最大绝对误差 %.9g" % (检查数, 最大误差))
for 差, 名, 实, 参 in sorted(最差, reverse=True)[:12]:
    print("  %s 实=%.9g 参=%.9g 差=%.9g" % (名, 实, 参, 差))
for 名 in ("cached_step 0[0]", "kv K 0 0", "kv V 0 0", "kv K 1 0", "kv V 1 0"):
    项 = [x for x in 最差 if x[1] == 名]
    if 项:
        print("  首项 %s 实=%.9g 参=%.9g 差=%.9g" % (项[0][1], 项[0][2], 项[0][3], 项[0][0]))
if 检查数 != 期望数 or 最大误差 > 1e-4:
    raise SystemExit(1)
