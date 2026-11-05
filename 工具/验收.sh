#!/bin/bash
# D1 验收：生成夹具 → 构建 → info/dump → 与期望逐行比对
# 用法：/bin/bash 工具/验收.sh        （全部一致退出 0）
export MSYS_NO_PATHCONV=1
export PATH=/usr/bin:/bin:/mingw64/bin:$PATH
cd /d/src/ryai || exit 9

python 工具/合成gguf.py || exit 1
/bin/bash 工具/构建.sh ryai || exit 1

mkdir -p 阶段
./构建/ryai.exe info 测试/玩具.gguf > 阶段/info.txt || exit 1
./构建/ryai.exe dump 测试/玩具.gguf token_embd.weight > 阶段/dump_token.txt || exit 1
./构建/ryai.exe dump 测试/玩具.gguf blk.0.attn_q.weight > 阶段/dump_q8.txt || exit 1
./构建/ryai.exe dump 测试/玩具.gguf blk.1.ffn_down.weight > 阶段/dump_q4.txt || exit 1

fail=0
对比() {
  if diff -u --strip-trailing-cr "测试/期望_$1.txt" "阶段/$2" > "阶段/差异_$1.txt"; then
    echo "一致: $1"
  else
    echo "不一致: $1（见 阶段/差异_$1.txt）"
    fail=1
  fi
}
对比 info  info.txt
对比 token dump_token.txt
对比 q8    dump_q8.txt
对比 q4    dump_q4.txt
exit $fail