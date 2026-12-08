#!/bin/bash
# D4 缓存验收：生成夹具 → 构建 → 运行 缓存前向验收 → 与 Python 参考对拍
# 用法：/bin/bash 工具/缓存验收.sh        （通过退出 0）
export MSYS_NO_PATHCONV=1
export PATH=/usr/bin:/bin:/mingw64/bin:$PATH
cd /d/src/ryai || exit 9

python 工具/合成前向.py || exit 1
/bin/bash 工具/构建.sh 缓存前向验收 || exit 1

mkdir -p 阶段
./构建/缓存前向验收.exe > 阶段/缓存前向.txt 2>&1
code=$?
cat 阶段/缓存前向.txt
if [ $code -ne 0 ]; then
  echo "缓存前向验收运行失败（退出码 $code）"
  exit 1
fi

python 工具/缓存前向比对.py 阶段/缓存前向.txt || exit 1
