#!/bin/bash
# D4 采样验收：生成夹具 → 构建 → 运行 采样验收 → 与 Python 参考逐候选/逐状态对拍
# 用法：/bin/bash 工具/采样验收.sh        （通过退出 0）
export MSYS_NO_PATHCONV=1
export PATH=/usr/bin:/bin:/mingw64/bin:$PATH
cd /d/src/ryai || exit 9

python 工具/合成前向.py || exit 1
/bin/bash 工具/构建.sh 采样验收 || exit 1

mkdir -p 阶段
./构建/采样验收.exe > 阶段/采样.txt 2>&1
code=$?
cat 阶段/采样.txt
if [ $code -ne 0 ]; then
  echo "采样验收运行失败（退出码 $code）"
  exit 1
fi

python 工具/采样比对.py 阶段/采样.txt || exit 1
