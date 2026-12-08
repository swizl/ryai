# ryai

用「日月」语言（`.心` 源码编译为原生 Windows 可执行文件）实现的本地大模型推理引擎，CLI 与 HTTP 接口对齐 Ollama 常用子集。

单机 CPU 推理，不做训练、不做 GPU。

目标模型：`Qwen2.5-0.5B-Instruct`（Q8_0/Q4_0）与 `TinyLlama-1.1B-Chat`（Q4_0）。

## 规划中的里程碑

| 里程碑 | 内容 | 验收 |
| --- | --- | --- |
| D1 GGUF 与张量 | GGUF v2/v3 头、元数据 KV、张量表、对齐；mmap 权重；F32/F16/Q8_0/Q4_0 反量化 | `ryai info 模型.gguf` 打印架构/层数/词表/量化；抽检 3 个张量的前 8 个值，与 llama.cpp 一致 |
| D2 分词器 | 从 GGUF 读取 vocab/merges；SentencePiece（Llama）与 byte-level BPE（Qwen2）；特殊 token | 100 条文本 encode→decode 往返一致；与 llama.cpp tokenize 结果逐 token 相同 |
| D3 单步前向 | RMSNorm、RoPE、GQA 注意力、SwiGLU、残差；单 token 无缓存前向 | 固定输入下最后一层 logits 与 llama.cpp 余弦相似度 ≥ 0.999 |
| D4 生成 | KV Cache、prefill + decode、温度/top-k/top-p/重复惩罚、流式输出；`ryai run` | 同一 prompt 生成 128 token 可读中英文；与参考实现前 32 token 重合率达标 |
| D5 性能与服务 | 量化矩阵乘内核、内存复用；HTTP `/api/generate`、`/api/chat` | 流式端到端可用；真实模型生成与参考逐 token 对拍；吞吐按实际能力记录 |
| D6 模型管理与健壮性 | `ryai pull/list/show/rm`（本地模型目录 + 校验和）、上下文长度限制、OOM 友好报错 | pull 模型 → run → serve → 客户端调用端到端可用 |

## 当前状态：D1–D6 已落地（GGUF 读取 + 反量化 + 分词器 + 前向 + KV Cache / 采样 / 流式生成 / HTTP 服务 / 模型管理）

### D1（已完成）

D1 验收项已通过（合成夹具对拍，尚未与真实 llama.cpp 模型抽检）：

- `源/gguf.心`：GGUF v2/v3 头（魔数 / 版本 / 张量数 / 元数据数）、元数据 KV（含数组，
  通用字段与 `<架构>.*` 两轮解析）、张量表（名 / 维数 / 类型 / 相对偏移 / 元素数）；
  整文件 `映射文件` 只读映射，数据区按 `general.alignment` 向上对齐。
- 反量化：F32 / F16 / Q8_0 / Q4_0（fp16 逐位还原；Q4_0 低半字节 = 元素 j、高半字节 = 元素 j+16）。
- `示例/ryai.心`：`ryai info <模型.gguf>` 打印版本 / 张量数 / 架构 / 名称 / 层数 /
  嵌入维度 / 注意力头 / 前馈维度 / 词表 / 分词器 / 量化 / 对齐 / 数据区起 / 张量类型统计；
  `ryai dump <模型.gguf> <张量名>` 打印该张量前 8 个反量化值。
- `工具/合成gguf.py` 生成最小 GGUF v3 夹具（F32/Q8_0/Q4_0 三张量）与四份期望文件；
  `工具/验收.sh` 一键「生成夹具 → 构建 → info/dump → 逐行对拍」。

张量布局地基（D1 前置）仍在 `源/模型.心`：`模型新建` / `张量登记` / `量化字节`
（F32 128 / F16 64 / Q8_0 34 / Q4_0 18 字节每 32 元素块）/ `向上对齐`（纯整数循环）。

### D2（已完成，2026-12-05）

- `源/gguf.心` 新增第三轮元数据解析：`tokenizer.ggml.model` / `tokens` / `scores` /
  `token_type` / `merges` / `bos_token_id` / `eos_token_id` / `unknown_token_id` /
  `padding_token_id` / `add_bos_token` / `add_eos_token`；数组元素逐项拷出映射区，
  缺省 token_type 补 0，llama 缺省 add_bos = 1；对外提供词数 / 词 / 类型 / 分数 /
  合并数 / 合并 / Bos / Eos / Unk / Pad / 加Bos / 加Eos 访问函数。
- `源/分词.心`：
  - SentencePiece（Llama）：空格→`▁`、首段补 `▁`，按最长匹配（上限 64 字符）切分；
    未命中按 UTF-8 字节回退 `<0xXX>`（缺省 `<unk>`）。
  - byte-level BPE（Qwen2 / GPT-2）：字节↔可见码点映射后，按 merges 的 rank 反复合并
    最小 rank 邻对（同 rank 左优先）。
  - 特殊 token：`token_type` 为 2/3/4 的条目按字面最长匹配，优先于普通切分；
    解码时跳过 2/3/4/5。
  - 解码：token → UTF-8 字节（`▁`→空格、字节码点反映射）→ 文本；
    词表 / merges / 特殊表按（词数，首词）自动重建，同一进程可切换模型。
- `示例/ryai.心`：新增 `ryai tok <模型.gguf> <文本>`（打印 ids 与片段）与
  `ryai detok <模型.gguf> <id...>`（把 id 还原为文本）。
- 验收：`工具/合成分词.py` 生成 llama/qwen 两套 GGUF 夹具 + 各 120 行语料与期望；
  `示例/分词验收.心` 对 240 行逐 token 比对并做 decode 往返，另覆盖特殊 token、
  add_bos、`<0x7E>` 字节回退、GPT-2 字节映射 0..255 往返；`工具/分词验收.sh`
  再对 `tok` / `detok` 命令行各做一次对拍。

D2 已知局限：本机无真实 GGUF 与 llama.cpp，未做真实模型 tokenize 对拍；SPM 采用最长匹配
而非 Viterbi（scores 已解析但未参与切分）；BPE 预切分为简化的字符类扫描（非 Qwen2 完整
正则），连续空白 / 标点组合的分段可能与官方实现不同；特殊 token 仅按 token_type 2/3/4 匹配。

### D3（已完成，2026-12-05）

- `源/gguf.心` 补齐前向所需架构字段：`attention.head_count_kv`、`attention.layer_norm_rms_epsilon`、
  `rope.freq_base`，并把张量 ne0（行宽）单独登记；新增层数 / 嵌入维度 / 注意力头 / KV 头 /
  前馈维度 / 词表 / 范数 eps / RoPE 基 / 张量行宽访问函数。
- `源/张量.心`：f32 连续缓冲原语——残差累加、矩阵乘向量（权重经 `GGUF反量化` 惰性取出，
  双精度累加后回写 f32）、RMS 归一。
- `源/前向.心`：token 嵌入 → N × (RMSNorm → GQA 注意力[NeoX 式 RoPE、因果掩码] → 残差 →
  RMSNorm → SwiGLU → 残差) → 输出 RMSNorm → 输出投影；多 token 一次前向，只写最后位置 logits。
- `示例/前向验收.心`：加载 2 层 / 16 维 / 4 头 / 2 KV 头的合成 LLaMA 夹具，跑 3 token 前向，
  逐行输出最后一个位置的 24 个 logits。
- `工具/合成前向.py` 生成夹具与独立 Python 参考实现（f32 存放、双精度累加、同一 RoPE / softmax /
  SwiGLU 运算顺序）；`工具/前向比对.py` 逐值比最大绝对误差与余弦；`工具/前向验收.sh` 一键跑通。
- 实测：最大绝对误差 4.84e-06，余弦相似度 1.0（判据分别为 ≤ 1e-4、≥ 0.999）。
- `示例/ryai.心` 新增 `ryai logits <模型.gguf> <id...>`，打印前 8 个 logits。

D3 已知局限：本机无真实 GGUF 与 llama.cpp，验收为「合成夹具 + 独立 Python 参考实现」对拍，
未做真实模型 logits 对照；日月自举编译器暂无 `字符串→浮点` 内建，数值对拍与余弦计算放在
Python 比对脚本中（日月侧以 `%g` 输出）；尚无 KV Cache，每个位置重复计算整段上下文。

### D4（实现完成，2026-12-08；合成夹具验收通过，真实模型待验）

- `源/缓存前向.心`：单实例缓存（句柄 `1`、容量 2048），K/V 在 RoPE 后按
  `层 × KV 头 × 位置 × 头维` 连续存放；对外 `缓存新建` / `缓存释放` / `缓存元素` /
  `前向预填充` / `前向解码` / `前向缓存`。`前向缓存` 约定 `起` 与已缓存位置一致，
  `号表` 只含本批 token，RoPE/缓存/注意力一律用绝对位置，成功后把缓存位置推进到 `止`。
- `源/采样.心`：重复惩罚 → 温度 → top-k → top-p → LCG 抽样的固定顺序；单实例，
  温度 ≤ 0 为贪心，历史保留最近 2048 token，固定种子完全可复现。
- `示例/ryai.心`：新增 `ryai run <模型.gguf> <提示>`，可选
  `--temp`（默认 0.8）/ `--top-k`（40）/ `--top-p`（0.95）/ `--repeat-penalty`（1.1）/
  `--seed`（42）/ `--max-new`（32）。每步对完整生成序列解码并只输出新增后缀，
  因此分块拼接严格等于最终文本；提示 token 预先计入重复惩罚历史。
- 验收：`示例/缓存前向验收.心` + `工具/缓存前向比对.py` 共 192 项（单 token 预填充、
  逐 token 解码、完整前缀预填充、两层全部 K/V），最大绝对误差 4.98e-06；
  `示例/采样验收.心` + `工具/采样比对.py` 共 180 项 / 60 步（默认、全保留边界、
  单候选边界、重复惩罚、低温）；`工具/run验收.sh` 覆盖同一参数两次输出一致、
  `--max-new` 1..8 的字节前缀一致、生成 token 数等于上限、`--temp 0` 可复现、
  EOS 立即停止（`测试/前向_eos.gguf` 把 `eos_token_id` 设为贪心首 token）。

D4 已知局限：EOS 停止由合成夹具覆盖，真实模型的多停止符尚未验证；真实模型的
生成已用独立 numpy 参考对拍（见 D5）。

### D5（实现完成，2026-12-08；真实模型验收通过）

- `源/服务.心`：ws2_32 FFI（WSAStartup / socket / bind / listen / accept / recv / send /
  closesocket），单线程 HTTP/1.1；请求在字节缓冲上解析（不逐码点操作大串），
  JSON 字符串字段与整数字段各有定位函数。端点：
  - `POST /api/tags`：返回已加载模型；
  - `POST /api/generate`：`{"model","prompt","stream",...,"options":{...}}`；
  - `POST /api/chat`：取 `messages[0].content`，按 Qwen ChatML 包装
    （`<|im_start|>user
…<|im_end|>
<|im_start|>assistant
`）。
  流式响应为 `HTTP/1.1 200` + `Transfer-Encoding: chunked`，每行一个 NDJSON：
  `{"model":"…","response":"…","done":false}`，结尾 `done:true`，最后 `0\r\n\r\n`。
- `示例/ryai.心`：新增 `ryai serve <模型.gguf> [--port 11434]`；每个请求先 `缓存重置`，
  从位置 0 重新预填充，支持连续请求。
- `源/分词.心`：`分词解码增量` 按码点边界输出，末尾不完整 UTF-8 序列暂不产出，
  多字节中文不会被截断。
- 真实模型验收（Qwen2.5-0.5B-Instruct Q4_0，`测试/qwen2.5-0.5b-instruct-q4_0.gguf`）：
  独立 numpy 参考 `阶段/_ref_qwen2.py`（mmap GGUF、Q4_0/Q8_0/F32/F16 反量化、RMSNorm、
  q/k/v bias、RoPE、GQA、SwiGLU、float64 累加、重复惩罚 1.1 贪心）：
  - 中文「你好」（id 108386）32 token：逐 token 完全一致（32/32），
    文本「牵着我，我怕你走丢，这是什么病？ 你可能是在说“牵羊”，…」；
  - 英文「Hello, world」（9707 11 1879）32 token：32/32，
    文本「! I am a beginner in Python programming. I have been learning it for about 2 weeks now …」。
- HTTP 实测：`/api/tags` 200；`/api/generate` 流式 NDJSON；`/api/chat` 流式输出
  「你好」「！」两 token 后再发 `done:true`，中文完整。
- 构建：`工具/构建.sh` 传 `--优化=2`。R17 起编译器把 9 个指针读写内建发成内部定义，
  `opt -O2` 内联后逐元素调用消失（优化后 bitcode 中已无 `取浮点32`/`取字节`）。
  R19 的 AVX2 内核在编译器侧 `源/运行时/运行时辅助.c`，由编译器 `build.sh` 以 `-O2` 构建，
  故使用前需先重建编译器运行时。
- 性能：Q4_0/Q8_0 矩阵乘走运行时 AVX2 内核（`矩阵乘向量块快速`，一次 FFI 算完整行，
  标量回退；运行时须 `-O2` 构建）；D5-P③ 起该内核内部按输出行切分到常驻线程池
  （默认 8 线程，`RYUE_GEMM_THREADS=0` 可强制串行对拍），其余运算在日月侧。
  内联前 1.88 s/token → R17 后 0.64 → R19 SIMD 后 ≈0.19 → R18 修复 + 贪心快路径后单核 ≈0.166
  → **8 线程 ≈0.081 s/token（≈6.0 / 12.3 token/s，相对最初约 23×）**（min-of-3，系统负载 0）。
  精度：AVX2 与逐元素 double 逐位一致，D3 夹具 192 项误差不变（4.98e-06）。曾尝试「4 行共享 x」
  的阻塞内核，数值一致但慢约 2.2 倍，已回退。

D5 已知局限：8 核 10 token/s 目标已达成（8 线程 ≈12.3 token/s）。服务为单线程、单连接串行，
请求体上限 64 KiB，未还原 `\uXXXX` 转义、未拼接多轮 messages。另：`ryai logits`（非缓存前向）与
缓存前向/参考实现在同一输入下数值不一致（生成不受影响），待查。
R18（真实模型贪心跨进程不可复现）已修复：根因是运行时「字符索引缓存」以指针为键，堆地址被复用后命中
陈旧索引，流式增量解码因此随机丢字/多字（token id 本身是确定的）。改为「长度 + 首尾指纹」校验后，
同命令连跑 10 次逐字节一致，`工具/run验收.sh` 已加入真实模型贪心重复性回归用例。

D1 已知局限：偏移与计数按 32 位读取，适用 < 2 GiB 的 GGUF；反量化暂不覆盖 K 系量化。

### D6（实现完成，2026-12-08）

- `源/模型库.心`：模型目录（`RYAI_MODELS` 优先，否则 `%USERPROFILE%\.ryai\models`）、模型名解析
  （已存在路径优先，其次 `目录/名字`、`目录/名字.gguf`）、`list` / `show` / `rm`、SHA-256 边车
  `<模型>.sha256`（拉取时写入，`list`/`show` 展示）。
- `pull`：本地路径（复制）与 `http://` 直链流式下载（`Content-Length` / `chunked` / 读到关闭三种模式）；
  `https://` 明确提示暂不支持。
- 上下文限制：`run` / `serve` 新增 `--ctx N`（默认 2048，上限 65536）；`run` 在预填充前校验
  `提示数 + max-new <= 上限`，`serve` 对超限请求返回 `{"error":"context length exceeded: ..."}` 后
  正常结束 chunked 响应。
- OOM 友好报错：KV 缓存分配失败、logits 缓冲分配失败均给出明确提示，并提示可用更小的 `--ctx`。
- 编译器/运行时新增内建（宿主与自举双链）：`文件SHA256`、`网络连接主机`、`指针有效`
  （日月层不支持指针与 0 比较，故提供整数判定）。
- 顺带修复：`/api/tags` 的 chunked 响应此前缺少终止块 `0\r\n\r\n`；`"stream": false` 带空格的 JSON
  此前会被误判为流式。
- 验收（2026-12-08）：`pull`（本地 + 本地 `python -m http.server` 直链，SHA-256 与 `Get-FileHash` 一致）
  → `list` / `show` → `run 名字`（真实模型）→ `serve` + Python 客户端（`/api/tags`、非流式
  `/api/generate` 返回 `done:true`）→ `rm` 全链路通过；D1–D5 验收与 `run验收.sh` 仍全绿。
- 局限：`https` 未实现（需 TLS）；模型目录只管理 `.gguf`；名字解析不做模糊/大小写归一；
  `pull` 无断点续传。

## 目录结构

```
源/配置.心      量化类型、块字节数、张量槽布局
源/模型.心      张量登记、对齐、字节数计算
源/gguf.心      GGUF 头 / 元数据 KV / 张量表 / 权重反量化 / 分词器元数据
源/分词.心      SentencePiece 与 byte-level BPE 编码 / 解码 / 特殊 token
源/张量.心      f32 张量原语（残差累加 / 矩阵乘向量 / RMS 归一）
源/前向.心      单步 / 短序列前向（RMSNorm / RoPE / GQA / SwiGLU / 残差）
源/缓存前向.心   KV Cache 前向（预填充 / 单步解码 / K/V 逐元素访问）
源/采样.心      确定性采样（重复惩罚 / 温度 / top-k / top-p / LCG）
源/服务.心      HTTP 服务（ws2_32 + chunked NDJSON）
源/模型库.心    模型目录 / pull（本地 + http 流式）/ list / show / rm / SHA-256
示例/冒烟.心    骨架冒烟（对齐 / 量化字节 / 张量布局 / 越界序号）
示例/ryai.心    CLI：info / dump / tok / detok / logits / run / serve / list / pull / show / rm
示例/分词验收.心 D2 分词验收（逐 token 对拍 + 往返 + 特殊 token + 字节映射）
示例/前向验收.心 D3 前向验收（输出最后位置 logits，供 Python 对拍）
示例/缓存前向验收.心 D4 缓存验收（预填充 / 解码 / 全量 K/V 输出）
示例/采样验收.心 D4 采样验收（五用例逐候选、逐状态对拍）
工具/构建.sh    调用日月编译器构建示例
工具/运行.sh    运行示例并打印退出码
工具/合成gguf.py 生成 D1 GGUF v3 夹具与期望文件
工具/合成分词.py 生成 D2 分词 GGUF 夹具、语料与期望
工具/合成前向.py 生成 D3 前向 GGUF 夹具、记号与期望（含独立 Python 参考前向）；另生成带 eos_token_id 的 `前向_eos.gguf`
工具/前向比对.py 对拍 日月 logits 与 Python 参考（最大绝对误差 / 余弦）
工具/缓存前向比对.py D4 独立缓存参考（192 项：logits / 完整前缀 / K/V）
工具/采样比对.py D4 独立采样参考（180 项 / 60 步）
工具/真实模型比对.py 真实 GGUF 的 numpy 参考前向与贪心生成（32 token 对拍）
工具/验收.sh    D1 验收（生成夹具 → 构建 → info/dump → 对拍）
工具/分词验收.sh D2 验收（生成夹具 → 构建 → 分词验收 + tok/detok 对拍）
工具/前向验收.sh D3 验收（生成夹具 → 构建 → 前向 + logits 对拍）
工具/缓存验收.sh D4 缓存验收（生成夹具 → 构建 → 预填充/解码 + 192 项对拍）
工具/采样验收.sh D4 采样验收（生成夹具 → 构建 → 180 项 / 60 步对拍）
工具/run验收.sh  D4 生成验收（确定性 / 流式前缀 / max-new 截断 / 贪心可复现）
```

## 构建与运行

依赖日月编译器（默认 `D:\src\riyue\riyue\日月.exe`）与 LLVM 工具链（`llvm-as` / `llc` / `ld.lld`）。

```bash
/bin/bash 工具/构建.sh 冒烟
/bin/bash 工具/运行.sh 冒烟

/bin/bash 工具/验收.sh        # D1
/bin/bash 工具/分词验收.sh    # D2
/bin/bash 工具/前向验收.sh    # D3
/bin/bash 工具/缓存验收.sh    # D4 缓存
/bin/bash 工具/采样验收.sh    # D4 采样
/bin/bash 工具/run验收.sh     # D4 生成

./构建/ryai.exe list
./构建/ryai.exe pull D:/models/qwen2.5-0.5b-instruct-q4_0.gguf qwen2.5
./构建/ryai.exe show qwen2.5
./构建/ryai.exe run qwen2.5 "你好" --ctx 2048 --max-new 32
./构建/ryai.exe rm qwen2.5

./构建/ryai.exe run 测试/前向.gguf "t5 t1 t9" --max-new 8 --seed 42

./构建/ryai.exe serve qwen2.5 --port 11434 --ctx 2048
```

模型目录由 `RYAI_MODELS` 指定；未设置时使用 `%USERPROFILE%\.ryai\models`。模型参数可写已存在的
文件路径，也可写模型目录中的名字（可省略 `.gguf`）。

构建产物写入 `构建/`（已忽略）。冒烟示例全部断言通过时退出码为 0，并打印 `=== ryai 骨架通过 ===`；
分词验收通过时打印 `=== ryai 分词通过 ===`。前向验收由 Python 比对脚本打印 `=== ryai 前向通过 ===`。
D4 缓存 / 采样验收分别打印「缓存前向检查 192 项」「采样检查 180 项通过（60 步）」，
`工具/run验收.sh` 逐项打印「一致: ...」并以退出码 0 表示全部通过。

## 约定

- 对象一律用整数句柄 / 槽号传递；全局 `值 = 名字;` 为只读配置量。
- 调用函数时实参个数须与形参一致（编译器已校验，F1 已修复）。
