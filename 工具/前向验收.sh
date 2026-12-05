#!/bin/bash
# D3 验收：生成前向夹具 → 构建 → 运行 前向验收 → 与 Python 参考 logits 对拍
# 用法：/bin/bash 工具/前向验收.sh        （通过退出 0）
export MSYS_NO_PATHCONV=1
export PATH=/usr/bin:/bin:/mingw64/bin:$PATH
cd /d/src/ryai || exit 9

python 工具/合成前向.py || exit 1
/bin/bash 工具/构建.sh 前向验收 || exit 1

mkdir -p 阶段
./构建/前向验收.exe > 阶段/前向验收.txt 2>&1
code=$?
cat 阶段/前向验收.txt
if [ $code -ne 0 ]; then
  echo "前向验收失败（退出码 $code）"
  exit 1
fi

python 工具/前向比对.py 测试/前向_期望.txt 阶段/前向验收.txt || exit 1
