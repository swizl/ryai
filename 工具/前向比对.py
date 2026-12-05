#!/usr/bin/env python3
# 对拍 日月 前向输出与 Python 参考 logits（D3 验收）
#
# 用法：python 工具/前向比对.py <期望文件> <日月输出文件>
# 判据：逐值最大绝对误差 <= 1e-4，且余弦相似度 >= 0.999
# 说明：日月 `打印` 浮点用 %g（6 位有效数字），因此容许 1e-4 的绝对误差。

import math
import re
import sys


if len(sys.argv) != 3:
    print("用法：python 工具/前向比对.py <期望文件> <日月输出文件>")
    raise SystemExit(2)

期望路径 = sys.argv[1]
输出路径 = sys.argv[2]

with open(期望路径, encoding="utf-8") as 文件:
    期望 = [float(x) for x in 文件.read().split()]

实际 = {}
格式 = re.compile(r"^logit\s+(\d+)\s*=\s*(\S+)$")
with open(输出路径, encoding="utf-8", errors="replace") as 文件:
    for 行 in 文件:
        命中 = 格式.match(行.strip())
        if 命中:
            实际[int(命中.group(1))] = float(命中.group(2))

if len(实际) != len(期望):
    print("[FAIL] logits 个数不一致：实际 %d，期望 %d" % (len(实际), len(期望)))
    raise SystemExit(1)

值表 = []
缺失 = []
for i in range(len(期望)):
    if i not in 实际:
        缺失.append(i)
    else:
        值表.append(实际[i])
if 缺失:
    print("[FAIL] 缺少 logit 下标：%s" % 缺失[:8])
    raise SystemExit(1)

最大差 = 0.0
点 = 0.0
方实 = 0.0
方期 = 0.0
for 实, 期 in zip(值表, 期望):
    差 = abs(实 - 期)
    if 差 > 最大差:
        最大差 = 差
    点 += 实 * 期
    方实 += 实 * 实
    方期 += 期 * 期

余弦 = 点 / (math.sqrt(方实) * math.sqrt(方期))

print("最大绝对误差: %.6g" % 最大差)
print("余弦相似度: %.6g" % 余弦)

if 最大差 > 1e-4:
    print("[FAIL] 逐值最大绝对误差超过 1e-4")
    raise SystemExit(1)
if 余弦 < 0.999:
    print("[FAIL] 余弦相似度低于 0.999")
    raise SystemExit(1)

print("=== ryai 前向通过 ===")
