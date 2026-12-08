#!/usr/bin/env python3
# 独立采样参考与日月采样输出对拍；不调用日月实现。
import math
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import 合成前向 as 模


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def 下个随机数(状态):
    值 = (状态 * 1103515245 + 12345) & 0xFFFFFFFF
    if 值 >= 0x80000000:
        值 -= 0x100000000
    return 值, (值 & 0x7FFFFFFF) / 2147483648.0


def 抽样(对数, 历史, 温度, 顶k, 顶p, 重复惩罚, 状态):
    数 = len(对数)
    概率 = [f32(x) for x in 对数]
    for 号 in 历史:
        if 0 <= 号 < 数:
            值 = 概率[号]
            概率[号] = f32(值 / 重复惩罚 if 值 > 0 else 值 * 重复惩罚)
    if 温度 > 0:
        概率 = [f32(x / 温度) for x in 概率]
    最大 = max(概率)
    指数 = [f32(math.pow(2.718281828459045, f32(x - 最大))) for x in 概率]
    顺序 = sorted(range(数), key=lambda i: (-指数[i], i))
    if 顶k <= 0 or 顶k > 数:
        顶k = 数
    顺序 = 顺序[:顶k]
    总 = sum(指数[i] for i in 顺序)
    累计 = 0.0
    候选 = []
    截断 = 0.0
    for i in 顺序:
        累计 += 指数[i] / 总
        候选.append(i)
        截断 = 累计
        if 顶p > 0 and 累计 >= 顶p:
            break
    状态, 随机值 = 下个随机数(状态)
    目标 = 随机值 * 截断
    累计 = 0.0
    选中 = 候选[0]
    for i in 候选:
        累计 += 指数[i] / 总
        if 目标 < 累计:
            选中 = i
            break
    return 选中, 状态, 候选, 指数


用例 = [
    ("默认", [0.320495963, -1.60675502, -1.25492978, 1.068, -0.169777, -1.98987,
              -0.147703, -0.488976, -0.152332, 1.62831, 0.591163, 0.547482,
              0.584995, -0.0862123, 0.644241, 0.863196, 0.654987, 0.234612,
              0.317146, 0.598395, -0.916102, 0.177438, -1.0487, 0.536848],
     [0, 1, 0], 0.8, 40, 0.95, 1.1, 42),
    ("边界_全保留", [-1.0, 0.0, 1.0, 2.0], [], 1.0, 0, 1.0, 1.0, 1),
    ("边界_单候选", [3.0, 2.0, 1.0], [0, 1, 2], 1.0, 1, 1.0, 1.0, 7),
    ("重复惩罚", [2.0, 1.0, 0.0, -1.0], [0, 0, 1], 1.0, 0, 1.0, 2.0, 20261205),
    ("低温", [0.0, 0.1, 0.2, 0.3], [], 0.2, 0, 1.0, 1.0, 42),
]
参数表 = []
for 序, (名, 对数, 历史, 温度, 顶k, 顶p, 重复惩罚, 种子) in enumerate(用例):
    # 与日月验收一致：词表固定 24，未写明的下标补 -100.0。
    对数 = list(对数) + [-100.0] * (24 - len(对数))
    初始历史 = list(历史)
    状态 = 种子
    步表 = []
    for _ in range(12):
        号, 状态, 候选, 概率 = 抽样(对数, 历史, 温度, 顶k, 顶p, 重复惩罚, 状态)
        步表.append((号, 状态, 候选, 概率))
        历史.append(号)
    参数表.append((名, 序, 温度, 顶k, 顶p, 重复惩罚, 种子, 初始历史, 步表))

行表 = [行.strip() for 行 in Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace").splitlines() if 行.strip()]
解析 = []
i = 0
while i < len(行表):
    if 行表[i].startswith("case"):
        解析.append(("case", 行表[i], 行表[i + 1:i + 6]))
        i += 6
    elif 行表[i].startswith("sample"):
        数 = int(行表[i + 5])
        解析.append(("sample", "sample %s %s" % (行表[i + 1], 行表[i + 2]), int(行表[i + 3]), int(行表[i + 4]), [int(x) for x in 行表[i + 8:i + 8 + 数]]))
        i += 8 + 数
    else:
        i += 1
检查 = 0
最大误差 = 0.0
样本 = 0
for 名, 序, 温度, 顶k, 顶p, 重复惩罚, 种子, 初始历史, 步表 in 参数表:
    标记 = "case %d" % 序
    项 = [x for x in 解析 if x[0] == "case" and x[1].replace(" ", "") == 标记.replace(" ", "")]
    if not 项:
        raise SystemExit("找不到 %r" % 标记)
    参数 = 项[0][2]
    if [float(x) for x in 参数] != [温度, 顶k, 顶p, 重复惩罚, 种子]:
        raise SystemExit("case %d 参数不一致: %r" % (序, 参数))
    for 步, (号, 状态, 候选, 概率) in enumerate(步表):
        标记 = "sample %d %d" % (序, 步)
        项 = [x for x in 解析 if x[0] == "sample" and x[1].replace(" ", "") == 标记.replace(" ", "")]
        if not 项:
            raise SystemExit("找不到 %r" % 标记)
        if 项[0][2] != 号:
            累计参 = 0.0
            总参 = sum(概率[i] for i in 候选)
            for i in 候选:
                累计参 += 概率[i] / 总参
            raise SystemExit("sample %d %d 实=%d 参=%d 候选实=%r 候选参=%r 状态实=%r 状态参=%r 累计参=%.17g 随机参=%.17g" % (序, 步, 项[0][2], 号, 项[0][4], 候选, 项[0][3], 状态, 累计参, (状态 & 0x7fffffff) / 2147483648.0))
        if 项[0][3] != 状态:
            raise SystemExit("sample %d %d 状态实=%d 参=%d" % (序, 步, 项[0][3], 状态))
        if 项[0][4] != 候选:
            raise SystemExit("sample %d %d 候选实=%r 参=%r" % (序, 步, 项[0][4], 候选))
        检查 += 3
        样本 += 1
print("采样检查 %d 项通过（%d 步）" % (检查, 样本))
if 检查 != 180 or 样本 != 60:
    raise SystemExit(1)
