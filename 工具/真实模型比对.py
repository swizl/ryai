# Qwen2.5-0.5B-Instruct Q4_0 的 numpy 参考实现：
#   - 直接读 GGUF（mmap），按需反量化 Q4_0 / Q8_0 / F32 / F16
#   - 实现 Qwen2 前向（RMSNorm、q/k/v bias、RoPE、GQA、SwiGLU）
#   - 贪心生成 N 个 token，打印 id 序列、解码文本、最后一个位置的 logits 前 8 值
# 用法：python _ref_qwen2.py <id...> [--new N]
import mmap
import struct
import sys

import numpy as np

路径 = r"D:\src\ryai\测试\qwen2.5-0.5b-instruct-q4_0.gguf"
for _i, _a in enumerate(sys.argv):
    if _a == "--model" and _i + 1 < len(sys.argv):
        路径 = sys.argv[_i + 1]


class 读器:
    def __init__(self, 文件):
        self.文件 = open(文件, "rb")
        self.mm = mmap.mmap(self.文件.fileno(), 0, access=mmap.ACCESS_READ)
        self.p = 0

    def u8(self):
        v = self.mm[self.p]
        self.p += 1
        return v

    def u16(self):
        v = struct.unpack_from("<H", self.mm, self.p)[0]
        self.p += 2
        return v

    def i16(self):
        v = struct.unpack_from("<h", self.mm, self.p)[0]
        self.p += 2
        return v

    def u32(self):
        v = struct.unpack_from("<I", self.mm, self.p)[0]
        self.p += 4
        return v

    def i32(self):
        v = struct.unpack_from("<i", self.mm, self.p)[0]
        self.p += 4
        return v

    def u64(self):
        v = struct.unpack_from("<Q", self.mm, self.p)[0]
        self.p += 8
        return v

    def i64(self):
        v = struct.unpack_from("<q", self.mm, self.p)[0]
        self.p += 8
        return v

    def f32(self):
        v = struct.unpack_from("<f", self.mm, self.p)[0]
        self.p += 4
        return v

    def f64(self):
        v = struct.unpack_from("<d", self.mm, self.p)[0]
        self.p += 8
        return v

    def 串(self):
        n = self.u64()
        s = self.mm[self.p:self.p + n].decode("utf-8", "replace")
        self.p += n
        return s

    def 值(self, 类):
        if 类 == 0:
            return self.u8()
        if 类 == 1:
            v = struct.unpack_from("<b", self.mm, self.p)[0]
            self.p += 1
            return v
        if 类 == 2:
            return self.u16()
        if 类 == 3:
            return self.i16()
        if 类 == 4:
            return self.u32()
        if 类 == 5:
            return self.i32()
        if 类 == 6:
            return self.f32()
        if 类 == 7:
            return self.u8() != 0
        if 类 == 8:
            return self.串()
        if 类 == 9:
            元类 = self.u32()
            数 = self.u64()
            return [self.值(元类) for _ in range(数)]
        if 类 == 10:
            return self.u64()
        if 类 == 11:
            return self.i64()
        if 类 == 12:
            return self.f64()
        raise ValueError("未知元数据类型 %d" % 类)


def 解析(文件):
    读 = 读器(文件)
    if bytes(读.mm[0:4]) != b"GGUF":
        raise ValueError("不是 GGUF")
    读.p = 4
    版本 = 读.u32()
    张量数 = 读.u64()
    元数 = 读.u64()
    元 = {}
    for _ in range(元数):
        键 = 读.串()
        类 = 读.u32()
        元[键] = 读.值(类)
    张量 = {}
    for _ in range(张量数):
        名 = 读.串()
        维数 = 读.u32()
        维 = [读.u64() for _ in range(维数)]
        型 = 读.u32()
        偏移 = 读.u64()
        张量[名] = (维, 型, 偏移)
    对齐 = 元.get("general.alignment", 32)
    起点 = (读.p + 对齐 - 1) // 对齐 * 对齐
    return 读, 版本, 元, 张量, 起点


def 行字节(型, ne0):
    if 型 == 0:
        return ne0 * 4
    if 型 == 1:
        return ne0 * 2
    if 型 == 2:
        return ne0 // 32 * 18
    if 型 == 8:
        return ne0 // 32 * 34
    raise ValueError("未支持的量化类型 %d" % 型)


def 反量化(读, 张量, 起点, 名, 行起=0, 行止=None):
    维, 型, 偏移 = 张量[名]
    ne0 = 维[0]
    行数 = 维[1] if len(维) > 1 else 1
    行止 = 行数 if 行止 is None else 行止
    数行 = 行止 - 行起
    起 = 起点 + 偏移 + 行起 * 行字节(型, ne0)
    if 型 == 0:
        值 = np.frombuffer(读.mm, dtype="<f4", count=数行 * ne0, offset=起)
        结果 = 值.reshape(数行, ne0).astype(np.float32)
    elif 型 == 1:
        值 = np.frombuffer(读.mm, dtype="<f2", count=数行 * ne0, offset=起)
        结果 = 值.reshape(数行, ne0).astype(np.float32)
    elif 型 == 2:
        块数 = ne0 // 32
        原 = np.frombuffer(读.mm, dtype=np.uint8, count=数行 * 块数 * 18, offset=起)
        块 = 原.reshape(数行 * 块数, 18)
        尺 = np.ascontiguousarray(块[:, 0:2]).view("<f2").astype(np.float32).reshape(-1, 1)
        qs = 块[:, 2:18]
        低 = (qs & 0x0F).astype(np.float32) - 8.0
        高 = (qs >> 4).astype(np.float32) - 8.0
        结果 = (np.concatenate([低, 高], axis=1) * 尺).reshape(数行, ne0)
    elif 型 == 8:
        块数 = ne0 // 32
        原 = np.frombuffer(读.mm, dtype=np.uint8, count=数行 * 块数 * 34, offset=起)
        块 = 原.reshape(数行 * 块数, 34)
        尺 = np.ascontiguousarray(块[:, 0:2]).view("<f2").astype(np.float32).reshape(-1, 1)
        qs = 块[:, 2:34].view(np.int8).astype(np.float32)
        结果 = (qs * 尺).reshape(数行, ne0)
    else:
        raise ValueError("未支持的量化类型 %d" % 型)
    if len(维) == 1:
        return 结果[0]
    return 结果


def 张量取(名):
    return 反量化(读, 张量表, 数据起点, 名)


def rms(值, 权, eps):
    return 值 / np.sqrt(np.mean(值 * 值) + eps) * 权


def 乘(矩, 值):
    # 与 ryai 的 double 累加对齐：矩阵乘用 float64
    return np.dot(矩.astype(np.float64), 值.astype(np.float64))


def silu(值):
    return 值 / (1.0 + np.exp(-值))


读, 版本, 元, 张量表, 数据起点 = 解析(路径)
层数 = 元["qwen2.block_count"]
n_embd = 元["qwen2.embedding_length"]
n_heads = 元["qwen2.attention.head_count"]
n_kv = 元["qwen2.attention.head_count_kv"]
n_ff = 元["qwen2.feed_forward_length"]
eps = 元["qwen2.attention.layer_norm_rms_epsilon"]
基 = 元["qwen2.rope.freq_base"]
词表 = 元["tokenizer.ggml.tokens"]
hd = n_embd // n_heads
kv_dim = n_kv * hd

print("层数=%d n_embd=%d 头=%d kv=%d ff=%d eps=%g rope=%g 词表=%d"
      % (层数, n_embd, n_heads, n_kv, n_ff, eps, 基, len(词表)))

# 逐层权重（float32），24 层全缓存约占 1.4 GB，这里按需取用并缓存
权重 = {}


def 层权(l):
    if l in 权重:
        return 权重[l]
    p = "blk.%d." % l
    w = {
        "attn_norm": 张量取(p + "attn_norm.weight"),
        "q": 张量取(p + "attn_q.weight"),
        "qb": 张量取(p + "attn_q.bias"),
        "k": 张量取(p + "attn_k.weight"),
        "kb": 张量取(p + "attn_k.bias"),
        "v": 张量取(p + "attn_v.weight"),
        "vb": 张量取(p + "attn_v.bias"),
        "o": 张量取(p + "attn_output.weight"),
        "ffn_norm": 张量取(p + "ffn_norm.weight"),
        "gate": 张量取(p + "ffn_gate.weight"),
        "up": 张量取(p + "ffn_up.weight"),
        "down": 张量取(p + "ffn_down.weight"),
    }
    权重[l] = w
    return w


输出范数 = 张量取("output_norm.weight")
输出权 = 张量表["output.weight"]
嵌入 = 张量表["token_embd.weight"]


def 嵌入行(号):
    return 反量化(读, 张量表, 数据起点, "token_embd.weight", 号, 号 + 1)[0]


def 位置编码(值, 位置):
    # llama 风格：i 与 i+32 成对旋转
    出 = 值.copy()
    for 头 in range(值.shape[0]):
        for i in range(hd // 2):
            角 = 位置 / (基 ** (2.0 * i / hd))
            c = np.cos(角)
            s = np.sin(角)
            x0 = 值[头, i]
            x1 = 值[头, i + hd // 2]
            出[头, i] = x0 * c - x1 * s
            出[头, i + hd // 2] = x0 * s + x1 * c
    return 出


def 前向追加(缓存, 号, 位置):
    x = 嵌入行(号).astype(np.float64)
    for l in range(层数):
        w = 层权(l)
        h = rms(x, w["attn_norm"], eps)
        q = 乘(w["q"], h) + w["qb"]
        k = 乘(w["k"], h) + w["kb"]
        v = 乘(w["v"], h) + w["vb"]
        q = 位置编码(q.reshape(n_heads, hd), 位置).reshape(-1)
        k = 位置编码(k.reshape(n_kv, hd), 位置).reshape(-1)
        if l not in 缓存:
            缓存[l] = (k.reshape(1, n_kv, hd), v.reshape(1, n_kv, hd))
        else:
            旧k, 旧v = 缓存[l]
            缓存[l] = (np.concatenate([旧k, k.reshape(1, n_kv, hd)]),
                       np.concatenate([旧v, v.reshape(1, n_kv, hd)]))
        K, V = 缓存[l]
        总 = K.shape[0]
        qh = q.reshape(n_heads, hd)
        出 = np.zeros((n_heads, hd), dtype=np.float32)
        for 头 in range(n_heads):
            kv = 头 * n_kv // n_heads
            分 = qh[头] @ K[:, kv, :].T / np.sqrt(hd)
            分 = np.exp(分 - 分.max())
            分 = 分 / 分.sum()
            出[头] = 分 @ V[:, kv, :]
        x = x + 乘(w["o"], 出.reshape(-1))
        h2 = rms(x, w["ffn_norm"], eps)
        g = 乘(w["gate"], h2)
        u = 乘(w["up"], h2)
        x = x + 乘(w["down"], silu(g) * u)
    x = rms(x, 输出范数, eps)
    行数 = 输出权[0][1]
    logits = np.empty(行数, dtype=np.float64)
    步 = 4096
    for 起 in range(0, 行数, 步):
        止 = min(起 + 步, 行数)
        logits[起:止] = 乘(反量化(读, 张量表, 数据起点, "output.weight", 起, 止), x)
    return logits


def 解码(号表):
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
         list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    逆 = {chr(c): b for b, c in zip(bs, cs)}
    段 = []
    for 号 in 号表:
        字 = 词表[号]
        for ch in 字:
            if ch in 逆:
                段.append(逆[ch])
            else:
                段.append(ord(ch) - 256 if ord(ch) >= 256 else ord(ch))
    return bytes(段).decode("utf-8", "replace")


def 重复惩罚(logits, 历史, 重复):
    # 与 ryai 采样一致：对历史里出现过的每个 token 逐个惩罚（重复出现则重复惩罚）
    for 号 in 历史:
        if 0 <= 号 < logits.shape[0]:
            if logits[号] > 0:
                logits[号] = logits[号] / 重复
            else:
                logits[号] = logits[号] * 重复
    return logits


def main():
    参数 = sys.argv[1:]
    新数 = 6
    号表 = []
    i = 0
    while i < len(参数):
        if 参数[i] == "--new":
            新数 = int(参数[i + 1])
            i += 2
        elif 参数[i] == "--model":
            i += 2
        else:
            号表.append(int(参数[i]))
            i += 1
    缓存 = {}
    logits = None
    for 位置, 号 in enumerate(号表):
        logits = 前向追加(缓存, 号, 位置)
    生成 = []
    历史 = list(号表)
    for 步 in range(新数):
        调 = 重复惩罚(logits.copy(), 历史, 1.1)
        号 = int(np.argmax(调))
        前2 = np.argsort(调)[-2:][::-1]
        print("步%d 号=%d 次=%d 差=%.4f" % (步, 号, 前2[1], 调[前2[0]] - 调[前2[1]]))
        生成.append(号)
        历史.append(号)
        logits = 前向追加(缓存, 号, len(号表) + 步)
    print("生成 id:", 生成)
    print("生成文本:", 解码(生成))
    print("末位 logits 前 8:", " ".join("%.6g" % v for v in logits[:8]))


main()
