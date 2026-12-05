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
| D5 性能与服务 | 多线程 matmul（按行切分）、量化矩阵乘内核、内存复用；HTTP `/api/generate`、`/api/chat` | 0.5B Q4 在 8 核 CPU ≥ 10 token/s；curl 流式返回 |
| D6 模型管理与健壮性 | `ryai pull/list/show/rm`（本地模型目录 + 校验和）、上下文长度限制、OOM 友好报错 | pull 模型 → run → serve → 客户端调用端到端可用 |

## 当前状态：D1–D3 已落地（GGUF 读取 + 反量化 + 分词器 + 单步前向）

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

D1 已知局限：偏移与计数按 32 位读取，适用 < 2 GiB 的 GGUF；反量化暂不覆盖 K 系量化。

## 目录结构

```
源/配置.心      量化类型、块字节数、张量槽布局
源/模型.心      张量登记、对齐、字节数计算
源/gguf.心      GGUF 头 / 元数据 KV / 张量表 / 权重反量化 / 分词器元数据
源/分词.心      SentencePiece 与 byte-level BPE 编码 / 解码 / 特殊 token
源/张量.心      f32 张量原语（残差累加 / 矩阵乘向量 / RMS 归一）
源/前向.心      单步 / 短序列前向（RMSNorm / RoPE / GQA / SwiGLU / 残差）
示例/冒烟.心    骨架冒烟（对齐 / 量化字节 / 张量布局 / 越界序号）
示例/ryai.心    CLI：info / dump / tok / detok / logits
示例/分词验收.心 D2 分词验收（逐 token 对拍 + 往返 + 特殊 token + 字节映射）
示例/前向验收.心 D3 前向验收（输出最后位置 logits，供 Python 对拍）
工具/构建.sh    调用日月编译器构建示例
工具/运行.sh    运行示例并打印退出码
工具/合成gguf.py 生成 D1 GGUF v3 夹具与期望文件
工具/合成分词.py 生成 D2 分词 GGUF 夹具、语料与期望
工具/合成前向.py 生成 D3 前向 GGUF 夹具、记号与期望（含独立 Python 参考前向）
工具/前向比对.py 对拍 日月 logits 与 Python 参考（最大绝对误差 / 余弦）
工具/验收.sh    D1 验收（生成夹具 → 构建 → info/dump → 对拍）
工具/分词验收.sh D2 验收（生成夹具 → 构建 → 分词验收 + tok/detok 对拍）
工具/前向验收.sh D3 验收（生成夹具 → 构建 → 前向 + logits 对拍）
```

## 构建与运行

依赖日月编译器（默认 `D:\src\riyue\riyue\日月.exe`）与 LLVM 工具链（`llvm-as` / `llc` / `ld.lld`）。

```bash
/bin/bash 工具/构建.sh 冒烟
/bin/bash 工具/运行.sh 冒烟

/bin/bash 工具/验收.sh        # D1
/bin/bash 工具/分词验收.sh    # D2
/bin/bash 工具/前向验收.sh    # D3
```

构建产物写入 `构建/`（已忽略）。冒烟示例全部断言通过时退出码为 0，并打印 `=== ryai 骨架通过 ===`；
分词验收通过时打印 `=== ryai 分词通过 ===`。前向验收由 Python 比对脚本打印 `=== ryai 前向通过 ===`。

## 约定

- 对象一律用整数句柄 / 槽号传递；全局 `值 = 名字;` 为只读配置量。
- 调用函数时实参个数须与形参一致（编译器已校验，F1 已修复）。
