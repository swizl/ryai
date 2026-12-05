#!/bin/bash
# D2 验收：生成分词夹具 → 构建 → 运行 分词验收（库级）+ tok/detok（命令行）
# 用法：/bin/bash 工具/分词验收.sh        （全部通过退出 0）
export MSYS_NO_PATHCONV=1
export PATH=/usr/bin:/bin:/mingw64/bin:$PATH
cd /d/src/ryai || exit 9

python 工具/合成分词.py || exit 1
/bin/bash 工具/构建.sh 分词验收 || exit 1
/bin/bash 工具/构建.sh ryai || exit 1

mkdir -p 阶段
./构建/分词验收.exe > 阶段/分词验收.txt 2>&1
code=$?
cat 阶段/分词验收.txt
if [ $code -ne 0 ]; then
  echo "分词验收失败（退出码 $code）"
  exit 1
fi

fail=0
exp1=$(sed -n '1p' 测试/期望_llama.txt | tr -d '\r')
got1=$(./构建/ryai.exe tok 测试/分词_llama.gguf '你好语言 world' | sed -n '1s/^ids: //p' | tr -d '\r')
if [ "$got1" = "$exp1" ]; then
  echo "一致: tok llama 第 1 行"
else
  echo "不一致: tok llama 第 1 行（实际 [$got1] 期望 [$exp1]）"
  fail=1
fi

got_text=$(./构建/ryai.exe detok 测试/分词_llama.gguf $exp1 | tr -d '\r')
if [ "$got_text" = "你好语言 world" ]; then
  echo "一致: detok llama 第 1 行"
else
  echo "不一致: detok llama 第 1 行（实际 [$got_text]）"
  fail=1
fi

exit $fail
