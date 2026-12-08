#!/bin/bash
# D4 run 验收：确定性、流式前缀一致、贪心可复现、max-new 截断
# 用法：/bin/bash 工具/run验收.sh        （全部通过退出 0）
export MSYS_NO_PATHCONV=1
export PATH=/usr/bin:/bin:/mingw64/bin:$PATH

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 9

MODEL=测试/前向.gguf
PROMPT="t5 t1 t9"
BIN=构建/ryai.exe
[ -x "$BIN" ] || { echo "缺少 $BIN（先跑 工具/构建.sh ryai）"; exit 9; }

TMP=阶段/run验收
mkdir -p "$TMP"
fail=0

# 夹具：基础夹具 + EOS 夹具（eos = 贪心首 token）
python 工具/合成前向.py > /dev/null || { echo "夹具生成失败"; exit 1; }

h() { sha256sum "$1" | cut -d' ' -f1; }

# 1) 确定性：同一组参数两次输出完全一致
"$BIN" run "$MODEL" "$PROMPT" --max-new 8 > "$TMP/d1.txt" || { echo "run 失败"; exit 1; }
"$BIN" run "$MODEL" "$PROMPT" --max-new 8 > "$TMP/d2.txt" || { echo "run 失败"; exit 1; }
if [ "$(h "$TMP/d1.txt")" = "$(h "$TMP/d2.txt")" ]; then
  echo "一致: 确定性"
else
  echo "不一致: 确定性"; fail=1
fi

# 2) 流式前缀：max-new 递增时，旧输出是新输出的字节前缀（去掉尾随换行）
for n in 1 2 3 4 5 6 7 8; do
  "$BIN" run "$MODEL" "$PROMPT" --max-new "$n" > "$TMP/p$n.txt" || { echo "run 失败"; exit 1; }
done
for n in 2 3 4 5 6 7 8; do
  p=$((n-1))
  LEN=$(wc -c < "$TMP/p$p.txt" | tr -d ' ')
  LEN=$((LEN-1))
  head -c "$LEN" "$TMP/p$n.txt" > "$TMP/pref.bin"
  head -c "$LEN" "$TMP/p$p.txt" > "$TMP/old.bin"
  if [ "$(h "$TMP/pref.bin")" = "$(h "$TMP/old.bin")" ]; then
    echo "一致: 前缀 $p -> $n"
  else
    echo "不一致: 前缀 $p -> $n"; fail=1
  fi
done

# 3) max-new 截断：生成 token 数等于上限
NUM=$(grep -o 't[0-9][0-9]*' "$TMP/p8.txt" | wc -l | tr -d ' ')
if [ "$NUM" = "8" ]; then
  echo "一致: max-new 截断(8)"
else
  echo "不一致: max-new 截断(实=$NUM 参=8)"; fail=1
fi

# 4) 贪心可复现：--temp 0 两次一致且非空
"$BIN" run "$MODEL" "$PROMPT" --temp 0 --max-new 4 > "$TMP/g1.txt" || { echo "run 失败"; exit 1; }
"$BIN" run "$MODEL" "$PROMPT" --temp 0 --max-new 4 > "$TMP/g2.txt" || { echo "run 失败"; exit 1; }
if [ "$(h "$TMP/g1.txt")" = "$(h "$TMP/g2.txt")" ] && [ -s "$TMP/g1.txt" ]; then
  echo "一致: 贪心可复现"
else
  echo "不一致: 贪心可复现"; fail=1
fi

# 4b) R18 回归：真实模型贪心跨进程重复性（模型文件可选，缺失则跳过）
REAL=测试/qwen2.5-0.5b-instruct-q4_0.gguf
if [ -f "$REAL" ]; then
  for k in 1 2 3; do
    "$BIN" run "$REAL" "Hello, world" --temp 0 --max-new 12 > "$TMP/r$k.txt" 2>/dev/null || { echo "run 失败"; exit 1; }
  done
  if [ "$(h "$TMP/r1.txt")" = "$(h "$TMP/r2.txt")" ] && \
     [ "$(h "$TMP/r1.txt")" = "$(h "$TMP/r3.txt")" ] && [ -s "$TMP/r1.txt" ]; then
    echo "一致: 真实模型贪心重复性"
  else
    echo "不一致: 真实模型贪心重复性"; fail=1
  fi
else
  echo "跳过: 真实模型贪心重复性（缺少 $REAL）"
fi

# 5) EOS 停止：夹具把 eos 设为贪心首 token，应在第一步即停止（输出仅换行）
"$BIN" run 测试/前向_eos.gguf "$PROMPT" --temp 0 --max-new 4 > "$TMP/eos.txt" || { echo "run 失败"; exit 1; }
EOSN=$(tr -d '\r\n' < "$TMP/eos.txt" | wc -c | tr -d ' ')
if [ "$EOSN" = "0" ]; then
  echo "一致: EOS 立即停止"
else
  echo "不一致: EOS 立即停止（残留 $EOSN 字节）"; fail=1
fi

exit $fail
