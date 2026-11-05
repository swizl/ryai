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

## 当前状态：D1 已落地（GGUF 读取 + 反量化）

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

已知局限：偏移与计数按 32 位读取，适用 < 2 GiB 的 GGUF；反量化暂不覆盖 K 系量化。

## 目录结构

```
源/配置.心      量化类型、块字节数、张量槽布局
源/模型.心      张量登记、对齐、字节数计算
源/gguf.心      GGUF 头 / 元数据 KV / 张量表 / 权重反量化
示例/冒烟.心    骨架冒烟（对齐 / 量化字节 / 张量布局 / 越界序号）
示例/ryai.心    CLI：info / dump
工具/构建.sh    调用日月编译器构建示例
工具/运行.sh    运行示例并打印退出码
工具/合成gguf.py 生成 GGUF v3 夹具与期望文件
工具/验收.sh    D1 验收（生成夹具 → 构建 → info/dump → 对拍）
```

## 构建与运行

依赖日月编译器（默认 `D:\src\riyue\riyue\日月.exe`）与 LLVM 工具链（`llvm-as` / `llc` / `ld.lld`）。

```bash
/bin/bash 工具/构建.sh 冒烟
/bin/bash 工具/运行.sh 冒烟
```

构建产物写入 `构建/`（已忽略）。冒烟示例全部断言通过时退出码为 0，并打印 `=== ryai 骨架通过 ===`。

## 约定

- 对象一律用整数句柄 / 槽号传递；全局 `值 = 名字;` 为只读配置量。
- 调用函数时实参个数须与形参一致（编译器已校验，F1 已修复）。
