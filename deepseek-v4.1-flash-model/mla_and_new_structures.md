# MLA 的吸收、V3 与 V4.1 的 attention 对比，以及 V4.1-Flash 的新结构

资料来源：

- DeepSeek-V3：`inference/model.py` 中的 MLA（[mla.py](mla.py) 摘录了 attention 部分）和 `inference/configs/config_671B.json`。
- DeepSeek-V4.1-Flash：`/dev/shm/DeepSeek-V4.1-Flash` 中的 `config.json`、`README.md`、`inference/model.py`。
- 本目录：[README.md](README.md)（整体结构）、[dsv41_flash.py](dsv41_flash.py)（伪代码）、[model_annotated.py](model_annotated.py)（可运行的精简版）。

记号：权重形状写成 [out, in]，激活写成 [b, s, …]。s 是 query 位置，t 是 KV 位置，h 是头。

内容：

1. MLA 的吸收原理（以 DeepSeek-V3 为例）
2. DeepSeek-V3 MLA 与 V4.1-Flash attention 的区别
3. Indexer 与 CSA2
4. V4.1-Flash 的其他新结构：CED、mHC、MoE、Engram、DSpark、视觉
5. 总表

---

## 1. MLA 的吸收原理（以 DeepSeek-V3 为例）

![MLA 的吸收：V3 naive、V3 absorb、V4.1](images/mla_absorb.png)

### 1.1 V3 attention 的参数

`config_671B.json` 中与 attention 有关的部分：

| 参数 | 值 | 对应的权重 [out, in] |
|---|---|---|
| dim | 7168 | |
| n_heads | 128 | |
| q_lora_rank | 1536 | `wq_a` [1536, 7168]，`wq_b` [128 × 192, 1536] |
| kv_lora_rank | 512 | `wkv_a` [512 + 64, 7168]，`wkv_b` [128 × 256, 512] |
| qk_nope_head_dim | 128 | |
| qk_rope_head_dim | 64 | |
| v_head_dim | 128 | `wo` [7168, 128 × 128] |

[mla.py](mla.py) 开头贴的是 `config_236B.json`（DeepSeek-V2，dim 5120），头数和各个 head 维度与 V3 相同。

### 1.2 naive：先把 latent 升维成每个头的 K、V

V3 `attn_impl == "naive"` 分支：

```python
q = wq_b(q_norm(wq_a(x)))                              # [b, s, 128 × 192]
q = q.view(b, s, 128, 192)                             # [b, s, 128, 128 + 64]
q_nope, q_pe = q.split([128, 64], dim=-1)              # [b, s, 128, 128]、[b, s, 128, 64]
q_pe = apply_rotary_emb(q_pe, freqs_cis)
kv, k_pe = wkv_a(x).split([512, 64], dim=-1)           # [b, s, 512]、[b, s, 64]
k_pe = apply_rotary_emb(k_pe, freqs_cis)               # 只有一份，128 个头共用
kv = wkv_b(kv_norm(kv)).view(b, s, 128, 128 + 128)     # 每个 token 都升维到每个头
k_nope, v = kv.split([128, 128], dim=-1)               # [b, s, 128, 128]、[b, s, 128, 128]
k = cat([k_nope, k_pe.expand(b, s, 128, 64)], dim=-1)  # [b, s, 128, 192]
k_cache[:b, start_pos:end_pos] = k                     # 每 token 128 × 192 个数
v_cache[:b, start_pos:end_pos] = v                     # 每 token 128 × 128 个数
q = cat([q_nope, q_pe], dim=-1)                        # [b, s, 128, 192]
scores = einsum("bshd,bthd->bsht", q, k_cache[:b, :end_pos]) * softmax_scale   # [b, s, 128, t]
o = einsum("bsht,bthd->bshd", scores.softmax(-1), v_cache[:b, :end_pos])     # [b, s, 128, 128]
x = wo(o.flatten(2))                                   # [b, s, 7168]
```

写成公式。把 `kv_norm` 之后的 latent 记为 $c_t\in\mathbb{R}^{512}$，`wkv_b` 按头拆成两块：

$$W^{UK}_h = \texttt{wkv\_b}[h,\ {:}128],\qquad W^{UV}_h = \texttt{wkv\_b}[h,\ 128{:}],\qquad W^{UK}_h,\ W^{UV}_h\in\mathbb{R}^{128\times 512}$$

$$k^C_{t,h} = W^{UK}_h\,c_t,\qquad v_{t,h} = W^{UV}_h\,c_t$$

$$\mathrm{score}_{s,t,h} = \frac{q^C_{s,h}\cdot k^C_{t,h} + q^R_{s,h}\cdot k^R_t}{\sqrt{192}},\qquad o_{s,h} = \sum_t p_{s,t,h}\,v_{t,h}$$

$q^C$、$q^R$ 就是 `q_nope`、`q_pe`，$k^R_t$ 就是 `k_pe`。每个头的 K、V 都只是同一个 512 维 $c_t$ 的线性函数。naive 的 cache 存的是升维之后每个头的 k 和 v，每 token 每层 128 × (192 + 128) = 40960 个数。

### 1.3 吸收的两步

**第一步（打分）：把 $W^{UK}_h$ 并进 q。**

$$q^C_{s,h}\cdot\big(W^{UK}_h\,c_t\big) = \big((W^{UK}_h)^\top q^C_{s,h}\big)\cdot c_t = \tilde q_{s,h}\cdot c_t,\qquad \tilde q_{s,h}\in\mathbb{R}^{512}$$

**第二步（输出）：先在 latent 空间做加权和，最后再升维。**

$$o_{s,h} = \sum_t p_{s,t,h}\,W^{UV}_h\,c_t = W^{UV}_h\Big(\sum_t p_{s,t,h}\,c_t\Big)$$

V3 `attn_impl == "absorb"` 分支（[mla.py](mla.py#L112-L127)）：

```python
wkv_b = wkv_b.weight.view(128, 256, 512)                               # [h, 128 + 128, 512]
q_nope = einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :128])              # [b, s, 128, 128] → [b, s, 128, 512]
kv_cache[:b, start_pos:end_pos] = kv_norm(kv)                          # 每 token 512 个数
pe_cache[:b, start_pos:end_pos] = k_pe                                 # 每 token 64 个数
scores = (einsum("bshc,btc->bsht", q_nope, kv_cache[:b, :end_pos])     # [b, s, 128, t]
          + einsum("bshr,btr->bsht", q_pe, pe_cache[:b, :end_pos])) * softmax_scale
x = einsum("bsht,btc->bshc", scores.softmax(-1), kv_cache[:b, :end_pos])  # [b, s, 128, 512]
x = einsum("bshc,hdc->bshd", x, wkv_b[:, -128:])                       # [b, s, 128, 128]
x = wo(x.flatten(2))                                                   # [b, s, 7168]
```

两步用到的都只是矩阵乘法的结合律。能这样做有三个前提：

1. $c_t$ 到 $k^C$、$v$ 之间只有线性变换。`kv_norm` 在升维之前，所以 cache 里存的就是 norm 之后的 $c_t$。
2. 同一个 $W^{UK}_h$、$W^{UV}_h$ 用在所有位置上，与位置无关。
3. 点积的值没有变，所以 `softmax_scale` 仍是 $1/\sqrt{192}$（开 YaRN 时再乘 $\text{mscale}^2$），不是 $1/\sqrt{576}$。

### 1.4 为什么 RoPE 要单独占 64 维

RoPE 是随位置变化的旋转 $R_t$，满足 $R_s^\top R_t = R_{t-s}$。如果把它加在 $k^C$ 上：

$$\big(R_s\,q^C_{s,h}\big)^\top\big(R_t\,W^{UK}_h\,c_t\big) = (q^C_{s,h})^\top\,R_{t-s}\,W^{UK}_h\,c_t$$

中间多出一个随相对位置变化的 $R_{t-s}$，$W^{UK}_h$ 就没法一次性并进 q：每个 key 位置都需要一个不同的 $\tilde q$，cache 里也就不能只存 $c_t$。

所以 MLA 把每个头的 q、k 拆成两部分（decoupled RoPE）：

- 128 维不加 RoPE，可以吸收；
- 64 维加 RoPE：k 这边是所有头共用的 $k^R_t$，单独存成 `pe_cache`；q 这边的 `q_pe` 保持不动。

### 1.5 吸收之后是什么

| | 每个头的 q | K | V |
|---|---|---|---|
| naive | $[q^C\Vert q^R]$，192 维 | 每个头各自的 $k_{t,h}$，192 维 | 每个头各自的 $v_{t,h}$，128 维 |
| absorb | $[\tilde q\Vert q^R]$，576 维 | 所有头共用 $[c_t\Vert k^R_t]$，576 维 | 所有头共用 $c_t$，512 维 |

吸收之后就是 **128 个 query 头共用 1 个 KV 头的 MQA**，K 576 维，V 512 维（V 就是 K 的前 512 维）。FlashMLA 这类 decode kernel 算的就是这个形态。

### 1.6 代价：decode 用 absorb，prefill 用 naive

每层的对比（V3 维度）：

| | naive（cache 存 k、v） | absorb（cache 存 latent） |
|---|---|---|
| 每 token 的 KV cache | 128 × (192 + 128) = 40960 个数 | 512 + 64 = 576 个数，约 1/71 |
| 每个 (query, key, 头) 的乘加 | 192 + 128 = 320 | 576 + 512 = 1088，约 3.4 倍 |
| 每个 token 的固定开销 | `wkv_b` 升维：512 × 32768 ≈ 16.8M 乘加 | q 吸收 8.4M + 输出升维 8.4M ≈ 16.8M 乘加 |
| decode 的算术强度（128 头，BF16 cache） | ≈ 1 FLOP/B | ≈ 242 FLOP/B |

- **decode**：每步只有 1 个 query，却要把整个 KV cache 读一遍，速度由带宽决定。absorb 读的数据少 71 倍，明显划算。
  - 242 FLOP/B 大约正好在 MI300X / MI325X 的平衡点附近（BF16 峰值约 1.3 PFLOPS，除以 5.3–6 TB/s，约 220–250 FLOP/B）。
  - 按 TP 切头时 latent cache 没法切，每张卡都要读完整一份。例如 TP8 每卡 16 个头，强度只剩约 30 FLOP/B，又变回受带宽限制。这也是 DeepSeek 模型常用 DP attention 的原因之一。
- **prefill**：受算力限制，attention 的计算量随长度平方增长。naive 形式每对 (query, key) 的乘加只有 absorb 的约 30%，所以推理引擎一般 prefill 用 naive（MHA）形式，decode 用 absorb 形式。
  - 有前缀缓存时，naive 形式要把缓存里的 latent 现场升维（每个缓存 token 约 16.8M 乘加），所以要按新 token 数和缓存长度取舍。

### 1.7 哪些矩阵没有合并

| 如果合并 | 合并后每头 | 分开时每头 |
|---|---|---|
| `wq_b` 的 nope 部分 × $W^{UK}$ | 512 × 1536 ≈ 786K | 128 × 1536 + 128 × 512 ≈ 262K |
| `wo` × $W^{UV}$ | 7168 × 512 ≈ 3.7M | 7168 × 128 + 128 × 512 ≈ 983K |

吸收只在"把每个 key 都要做的计算，挪到每个 query 做一次"时划算。把两个小矩阵乘成一个大矩阵，参数和计算反而都变多。

### 1.8 数值验证

用 V3 的头数和维度、随机权重、float64，比较两种写法：

```python
import torch

torch.manual_seed(0)
dt, H, NOPE, ROPE, V, C, S = torch.float64, 128, 128, 64, 128, 512, 16


def rms(t):
    return t / t.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()


def rope(t):  # 按位置旋转最后一维，(2i, 2i+1) 一对
    f = 10000 ** (-torch.arange(0, t.size(-1), 2, dtype=dt) / t.size(-1))
    ang = torch.arange(S, dtype=dt)[:, None] * f
    cos, sin = (a.view(S, *[1] * (t.dim() - 2), -1) for a in (ang.cos(), ang.sin()))
    a, b = t[..., 0::2], t[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


q_nope, q_pe = torch.randn(S, H, NOPE, dtype=dt), rope(torch.randn(S, H, ROPE, dtype=dt))
c, k_pe = rms(torch.randn(S, C, dtype=dt)), rope(torch.randn(S, ROPE, dtype=dt))
w_uk, w_uv = torch.randn(H, NOPE, C, dtype=dt) / C**0.5, torch.randn(H, V, C, dtype=dt) / C**0.5
mask, scale = torch.full((S, S), float("-inf"), dtype=dt).triu(1)[:, None], (NOPE + ROPE) ** -0.5

# naive：每个头升维出 k_nope、v
k_nope, v = torch.einsum("hdc,tc->thd", w_uk, c), torch.einsum("hdc,tc->thd", w_uv, c)
p = (torch.einsum("shd,thd->sht", q_nope, k_nope) + torch.einsum("shr,tr->sht", q_pe, k_pe)) * scale + mask
o_naive = torch.einsum("sht,thd->shd", p.softmax(-1), v)

# absorb：W_UK 并进 q，W_UV 放到最后
q_c = torch.einsum("shd,hdc->shc", q_nope, w_uk)
p = (torch.einsum("shc,tc->sht", q_c, c) + torch.einsum("shr,tr->sht", q_pe, k_pe)) * scale + mask
o_absorb = torch.einsum("shc,hdc->shd", torch.einsum("sht,tc->shc", p.softmax(-1), c), w_uv)
print(f"max |naive - absorb| = {(o_naive - o_absorb).abs().max():.1e}")
```

输出 `max |naive - absorb| = 4.0e-15`，两种写法相等，差别只是浮点误差。

### 1.9 和 V4.1 的关系

V4.1 的 attention 和 V3 吸收后的形态基本一样，只是没有单独的升维矩阵（细节见第 2 节）：

- **q**：`wq_b` 直接输出每头 512 维，前 448 维不加 RoPE，后 64 维加 RoPE。作用相当于 V3 吸收后的 $[\tilde q\Vert q^R]$（512 + 64 维），等于直接训练 $\tilde q$。
  - 每头的秩也不再被 128 卡住。V3 里 $\tilde q_h = (W^{UK}_h)^\top W^{UQ}_h\,c^Q$ 要经过 128 维的 $q^C_h$，这个映射的秩不超过 128。（$W^{UQ}_h$ 是 `wq_b` 中第 h 个头的 nope 部分 [128, 1536]，$c^Q$ = `q_norm(wq_a(x))`。）
  - V4.1 每头是一个 [512, 1280] 的矩阵，秩最多 512。
- **RoPE**：没有要吸收的矩阵了，可以直接转 latent 的最后 64 维，所以不需要 `pe_cache`。K 和 V 是同一个 512 维向量。
- **代价**：V 里带了 RoPE，attention 输出的最后 64 维要按 query 位置转回来。V3 的 V 是 $c_t$，不带 RoPE，不需要这一步。
- **输出投影**：V3 的"$W^{UV}$ + `wo`"换成了分 8 组的 `wo_a` 加 `wo_b`。V3 每个头的输出先压到 128 维；V4.1 每 8 个头（4096 维）共用一个 1024 维的瓶颈。
- **计算形态**：没有 naive 形式可以切换，prefill 和 decode 都是 64 个 query 头共用 1 个 512 维 KV 头。
  - 每个 query 只看 128 + 512 个 KV，所以每个 query 的 attention 计算量不随上下文变长。
  - indexer 的打分仍随上下文增长，见 3.3 节。

---

## 2. DeepSeek-V3 MLA 与 V4.1-Flash attention 的区别

### 2.1 对照表

| | DeepSeek-V3 | DeepSeek-V4.1-Flash |
|---|---|---|
| query 头数 | 128 | 64 |
| q_lora_rank | 1536 | 1280 |
| 每头 q 的维度 | 128（不加 RoPE）+ 64（RoPE）= 192；吸收后 512 + 64 = 576 | 512，其中最后 64 维加 RoPE |
| 每 token 存的 KV | latent $c_t$ 512 维 + `k_pe` 64 维 | `kv` 512 维（最后 64 维已加 RoPE） |
| K 和 V | K = $[c_t\Vert k^R_t]$，576 维；V = $c_t$，512 维 | K = V = `kv`，512 维 |
| 升维矩阵 | `wkv_b` [128 × 256, 512]，即 $W^{UK}$、$W^{UV}$ | 没有 |
| RoPE | 单独的 64 维（decoupled） | 在 512 维的最后 64 维上原地转，输出再转回来 |
| softmax scale | $1/\sqrt{192}$（开 YaRN 时再乘 mscale²） | $1/\sqrt{512}$ |
| attention sink | 无 | 每个头一个可学习的 logit |
| 输出投影 | 每头 $W^{UV}_h$（512 → 128），再接 `wo` [7168, 128 × 128] | `wo_a`：8 组，每组 [1024, 4096]；再接 `wo_b` [5120, 8192] |
| 每个 query 看的位置 | 前面全部 | 本层最近 128 个 + 压缩 KV 中选出的 512 个 |
| 计算形式 | naive（prefill）和 absorb（decode）两种 | 只有一种，就是 absorb 的形态 |
| 每层每 token 的 KV cache | 576 个数（参考实现 BF16，1152 B） | 只有 L2、L8、L14、L20 存随上下文增长的 KV（FP4）；每层另有 128 个 token 的滑窗（FP8） |
| 全模型每 token 的 KV cache | 61 层 × 1152 B ≈ 70 KB | 890 B（全局部分），外加每个序列固定约 2.6 MB 的滑窗 |

### 2.2 逐步对照

V3 按吸收后的形式写，V4.1 按参考实现写（省略量化）。

**① q**

```python
# V3
c_q = q_norm(wq_a(x))                                  # [b, s, 1536]，wq_a [1536, 7168]
q = wq_b(c_q).view(b, s, 128, 128 + 64)                # wq_b [128 × 192, 1536]
q_nope, q_pe = q.split([128, 64], dim=-1)              # [b, s, 128, 128]、[b, s, 128, 64]
q_pe = rope(q_pe)
q_nope = einsum("bshd,hdc->bshc", q_nope, w_uk)        # [b, s, 128, 512]，w_uk = wkv_b[:, :128]，[128, 128, 512]

# V4.1
qr = q_norm(wq_a(x))                                   # [b, s, 1280]，wq_a [1280, 5120]
q = wq_b(qr).view(b, s, 64, 448 + 64)                  # wq_b [64 × 512, 1280]
q[..., 448:] = rope(q[..., 448:])                      # 同一个向量：前 448 维不转，后 64 维转
```

- 每头参与打分的维度：V3 是 512（nope，吸收后）+ 64（rope）= 576；V4.1 是 448 + 64 = 512。
- 秩：V3 的 512 维 nope 部分由 128 维的 `q_nope` 乘出来，秩不超过 128；V4.1 的 448 维 nope 部分秩最多 448。
- 头数减半：吸收后 q 一共 V3 128 × 576 = 73728 维，V4.1 64 × 512 = 32768 维。
- V4.1 的 `qr` 还是 indexer 的输入（`indexer.wq_b`），V3 没有 indexer。

**② KV**

```python
# V3
kv, k_pe = wkv_a(x).split([512, 64], dim=-1)           # wkv_a [512 + 64, 7168]
c = kv_norm(kv)                                        # [b, s, 512]，不加 RoPE
k_pe = rope(k_pe)                                      # [b, s, 64]，不过 norm，各头共用

# V4.1
kv = kv_norm(wkv(x))                                   # [b, s, 512]，wkv [512, 5120]，整个 512 维过 norm
kv[..., 448:] = rope(kv[..., 448:])                    # K = V = kv
```

- V3：K = $[c\Vert k^R]$（576 维），V = $c$（512 维）。V4.1：K = V = `kv`（512 维），V 里也带着 64 维 RoPE。
- V3 的 `kv_norm` 只作用在 512 维 $c$ 上；V4.1 的 `kv_norm` 作用在整个 512 维上，然后再转后 64 维。
- V4.1 每层自己的 `wkv` 只产生滑窗用的 KV。远处的 KV 由 Full 层的 compressor 用另一组权重产生，见 ③。

**③ KV cache**

```python
# V3：每层、每个 token 都存
kv_cache[:b, start_pos:end_pos] = c                    # 每 token 512 个数
pe_cache[:b, start_pos:end_pos] = k_pe                 # 每 token 64 个数

# V4.1：每层只存最近 128 个；远处的 KV 只有 Full 层存，几层共用
window_kv_cache[:b, start_pos % 128] = kv              # 每层，环形缓冲 128 格，FP8（decode）
if is_full_layer:                                      # L2/8/14（r = 2）、L20（r = 1）
    latent = compressor(x)                             # [b, s / r, 512]，compressor.wkv 是另一组权重
    k_cache[:b, start_pos // r : end_pos // r] = rope(k_norm(wk(latent)))   # index K，FP4
    compress_kv_cache[:b, start_pos // r : end_pos // r] = rope(latent)     # 压缩 KV，FP4
```

- V3 每层存每个 token：61 层 × 576 × 2 B ≈ 70 KB/token。V4.1 随上下文增长的只有 4 个 Full 层，合计 890 B/token；每层另有固定 128 个 token 的滑窗。
- V3 每层的 K/V 都来自本层自己的输入。V4.1 的压缩 KV 来自 Full 层，Reuse、Reindex 层读别人的：encoder 每 6 层一组，decoder 20 层共用 L20 的。

**④ 打分**

```python
# V3：看前面全部 t 个位置
scores = (einsum("bshc,btc->bsht", q_nope, kv_cache[:b, :end_pos])
          + einsum("bshr,btr->bsht", q_pe, pe_cache[:b, :end_pos])) / sqrt(192)   # [b, s, 128, t]
p = softmax(scores + causal_mask)

# V4.1：本层最近 128 个 + 压缩 KV 中 indexer 选出的 512 个，放在同一个 softmax 里
kv_sel = cat([window_kv, gather(compress_kv, topk_idxs)], dim=-2)   # [b, s, 640, 512]
scores = einsum("bshc,bstc->bsht", q, kv_sel) / sqrt(512)            # [b, s, 64, 640]
p = softmax(cat([scores, attn_sink], dim=-1))[..., :-1]              # attn_sink [64] 只进分母
```

- V4.1 同一个 softmax 里的 640 个 key 有两种来源：128 个来自本层的 `wkv`，512 个来自 Full 层的 compressor。两者都是"前 448 维不转、后 64 维转"的 512 维向量。V3 一层里所有 key 都来自同一个投影。
- scale：V3 用吸收前的维度，$1/\sqrt{192}$；V4.1 是 $1/\sqrt{512}$。
- 选哪 512 个由 indexer 决定（第 3 节）；V3 不需要选。

**⑤ 输出**

```python
# V3
o_c = einsum("bsht,btc->bshc", p, kv_cache[:b, :end_pos])            # [b, s, 128, 512]
o = einsum("bshc,hdc->bshd", o_c, w_uv)                              # [b, s, 128, 128]，w_uv = wkv_b[:, 128:]
x = wo(o.flatten(2))                                                 # [b, s, 7168]，wo [7168, 128 × 128]

# V4.1
o = einsum("bsht,bstc->bshc", p, kv_sel)                             # [b, s, 64, 512]
o[..., 448:] = rope(o[..., 448:], inverse=True)                      # 按 query 位置转回来
o = einsum("bsgd,grd->bsgr", o.view(b, s, 8, 4096), wo_a.view(8, 1024, 4096))   # [b, s, 8, 1024]
x = wo_b(o.flatten(2))                                               # [b, s, 5120]，wo_b [5120, 8 × 1024]
```

- 瓶颈：V3 每个头先压到 128 维（$W^{UV}_h$）；V4.1 每 8 个头（4096 维）共用一个 1024 维（`wo_a` 的一组）。
- V4.1 的 V 带 RoPE，多一步反转；V3 没有。

完整的伪代码（包括 prefill 时滑窗怎么取、5 种层各自怎么得到压缩 KV）见 [dsv41_flash.py](dsv41_flash.py) 第 2、3 节。

### 2.3 逐项说明

1. **q 直接在 latent 空间。** V3 吸收后的 $\tilde q_{s,h} = (W^{UK}_h)^\top q^C_{s,h}$ 由 128 维向量乘出来，只能落在 512 维空间里的一个 128 维子空间。V4.1 的 `wq_b` 每头直接输出 512 维（448 维不加 RoPE + 64 维加 RoPE），没有这个限制，也就不存在可以切换的 naive 形式。
2. **RoPE 放进 latent 的最后 64 维。** 没有 $W^{UK}$ 需要吸收了，RoPE 可以直接加在共用的 512 维向量上，不需要单独的 `pe_cache`，K = V。代价是 V 也带着旋转：输出的最后 64 维是 $\sum_t p\,R_t\,kv_t$。所以要按 query 位置 $s$ 再转回去（`inverse=True`），得到 $\sum_t p\,R_{t-s}\,kv_t$，只剩相对位置。V3 的 V 是 $c_t$，不带 RoPE，没有这一步。
3. **输出投影改成分组低秩。** V3 是每头 $W^{UV}_h$（512 → 128）再接 `wo`；V4.1 把 64 个头分成 8 组，每组 8 × 512 = 4096 维经 `wo_a` 降到 1024，拼成 8192 维再经 `wo_b` 回到 5120。每 token 的乘加：V3 约 8.4M + 117M，V4.1 约 33.6M + 41.9M。
4. **attention sink。** 每个头一个可学习的 logit，只进 softmax 的分母，相当于多一个 value 为 0 的位置，头可以把一部分注意力"放空"。
5. **scale 与 RoPE 参数。** scale 是 $1/\sqrt{512}$。只有滑窗的层（L0、L1、DSpark）用 `rope_theta` = 10000、不加 YaRN；有压缩 KV 的层用 `compress_rope_theta` = 160000，加 YaRN（factor 16，原长 65536）。
6. **稀疏。** 每个 query 只看本层最近 128 个 token 的 kv，加上压缩 KV 中 indexer 选出的 512 个。每个 query 的 attention 计算量与上下文长度无关，所以 prefill 也不需要换回 naive 形式（indexer 的打分仍随长度增长，见 3.3 节）。
7. **精度。** 滑窗 KV 是 FP8；压缩 KV 是 FP4（E2M1，每 16 个一个 E4M3 scale）；index K 是 FP4（每 32 个一个 E8M0 scale）。V3 参考实现的 KV cache 是 BF16。

### 2.4 参数、计算量和 KV 读取量

每层、每个 token，只算 attention（乘加次数；t 是上下文长度）：

| | V3（absorb） | V4.1-Flash |
|---|---|---|
| 投影参数 | `wq_a` 11.0M + `wq_b` 37.7M + `wkv_a` 4.1M + `wkv_b` 16.8M + `wo` 117.4M ≈ 187M | `wq_a` 6.6M + `wq_b` 41.9M + `wkv` 2.6M + `wo_a` 33.6M + `wo_b` 41.9M ≈ 127M |
| 另外的参数 | 无 | Full 层：compressor 2.6M（r = 1）或 5.2M（r = 2），indexer 5.5M；Reindex 层：indexer 5.4M |
| 投影乘加（与 t 无关） | ≈ 187M（吸收后 $W^{UK}$、$W^{UV}$ 每个 query 各用一次） | ≈ 127M |
| attention 核心乘加 | 128 × (576 + 512) × t ≈ 139K × t | 64 × (512 + 512) × 640 ≈ 41.9M；L0、L1 只有 128 个位置，8.4M |
| indexer 打分乘加 | 无 | Full、Reindex 层：32 × 128 × t′（t′ = t / 2、t，或候选池的 16384） |
| decode 读 KV | 576 × 2 B × t = 1152 B × t（BF16） | 滑窗 128 × 512 B + 选中的 512 × 288 B ≈ 213 KB；index 层另读 68 B × t′ |
| prefill 中随长度平方增长的部分 | 每层都有：每对 (query, key) 128 × 320 = 40960 次（naive 形式） | 只有 indexer：每对 (query, 压缩位置) 32 × 128 = 4096 次，FP4 |

例子：上下文 t = 128K（131072），单个序列，一个 decode step，全模型（只算 attention）：

| | V3 | V4.1-Flash |
|---|---|---|
| 投影乘加 | 61 × 187M ≈ 11.4G | 40 × 127M + compressor、indexer ≈ 5.1G |
| attention 核心乘加 | 61 × 139K × 131072 ≈ 1.11T | 38 × 41.9M + 2 × 8.4M ≈ 1.6G |
| indexer 乘加 | 无 | 3 × 4096 × 65536 + 4096 × 131072 + 4 × 4096 × 16384 ≈ 1.6G |
| 读 KV | 61 × 1152 B × 131072 ≈ 9.2 GB（FP8 cache 减半） | ≈ 35 MB |

- V3 在长上下文时，attention 的计算几乎全在核心部分（t = 128K 时约 99%），而且要把整个 cache 读一遍。V4.1 的核心部分只和投影同一量级。
- V4.1 读 KV 的 35 MB 由三部分组成：
  - 滑窗：40 × 128 × 512 B ≈ 2.6 MB；
  - 选中的压缩 KV：38 × 512 × 288 B ≈ 5.6 MB；
  - index K：L2/8/14 各 65536 × 68 B，L20 131072 × 68 B，L24–36 各 16384 × 68 B，合计约 26.7 MB。
- L24–36 按设计只扫候选池。参考实现扫全部位置，读 KV 合计约 66 MB，indexer 乘加约 3.5G。

### 2.5 两种 KV cache：哪些要保存，为什么用两套投影

**跨步保存的只有这几样：**

| cache | 谁有 | 内容 | 精度 |
|---|---|---|---|
| `window_kv_cache` [b, 128, 512] | 所有层（含 DSpark） | 本层最近 128 个 token 的 `kv`，环形缓冲 | FP8 |
| `compress_kv_cache` [b, max_seq/r, 512] | Full 层：L2、L8、L14、L20 | compressor 的输出 | FP4 |
| `indexer.k_cache` [b, max_seq/r, 128] | Full 层 | index K | FP4 |
| `kv_state`、`score_state` [b, 2, 512] | L2、L8、L14 | 还没凑满一组的 token | FP32 |

- [dsv41_flash.py](dsv41_flash.py) 里的 `kv`、`win_kv`、`latent`、`sel_kv`、`topk_idxs` 都是这一步的临时量；`compress_kv`、`index_k` 是 cache 的切片。
- 每个新 token 在每份 cache 里只算、只写一次，旧 token 只读不重算。唯一的重算是 SWA Bounded Replay（见 4.1 节）。

**两种 cache 的投影矩阵不同。** checkpoint（`model.safetensors.index.json`）里是两组独立的参数：

| 层 | 滑窗 KV | 压缩 KV |
|---|---|---|
| L0、L1 | `attn.wkv`（FP8）+ `attn.kv_norm` | 无 |
| L2、L8、L14 | `attn.wkv` + `attn.kv_norm` | `attn.compressor.wkv`、`compressor.wgate`、`compressor.norm`（BF16，计算时转 FP32） |
| L20 | `attn.wkv` + `attn.kv_norm` | `attn.compressor.wkv`、`compressor.norm`（BF16） |
| Reuse、Reindex 层 | `attn.wkv` + `attn.kv_norm` | 没有自己的，读 Full 层写好的 |

两者的输入都是同一个 x（attention 的输入），形状也都是 [512, 5120]。把 L2、L20 的两个矩阵读出来比较（`attn.wkv` 先从 FP8 反量化）：

| | 整体余弦 | 逐行余弦均值 | 行空间重合度（随机约 0.10） |
|---|---|---|---|
| L2 | −0.14 | −0.13 | 0.15 |
| L20 | +0.01 | +0.01 | 0.02 |

- 行空间重合度：`compressor.wkv` 的行有多少能量落在 `attn.wkv` 的行空间里（那是 5120 维里的一个 512 维子空间）。两个随机矩阵约为 512 / 5120 = 0.10。
- 结论：两个矩阵基本无关，不是同一个矩阵的拷贝。L20 的重合度低于随机，说明全局 KV 读的是 x 里和滑窗 KV 几乎互补的方向（这一点是从数值推出来的）。

为什么要两套（根据参考实现和 README 推断）：

1. **用的人不同。**
   - 滑窗 KV 只给本层自己用，只覆盖最近 128 个 token，所以 40 层各有一份。
   - 压缩 KV 是一组层共用的长程记忆：encoder 里每 6 层共用一份，decoder 的 20 层都读 L20 那份。Reuse 层根本没有 compressor，它的远处 KV 本来就来自别的层。
   - L20 的 compressor 就是 README 说的"decoder 的全局 KV 由 encoder 最后的输出投影得到"，要训练成对 20 个 decoder 层都有用。
   - 压缩 latent（加 RoPE 之前）还要送去算 index K，也要适合 indexer 打分。
2. **算法不同。** ratio 2 要把 2 个 token 按逐通道的 softmax 权重合成 1 个，`compressor.wkv` 产生的是"待合并的值"，要和 `wgate` 配对使用，并且用 FP32 算。
3. **存法不同。** 滑窗只存最近 128 个，FP8；压缩 KV 存全部历史，FP4。分开训练才能让各自适应自己的精度和用途。
4. **代价很小。** 只有 4 个 Full 层多一个 [512, 5120] 的投影，ratio 2 再加一个 `wgate`，每层 2.6M 到 5.2M 参数。

**两种 key 放在同一个 softmax 里也没有问题。**

- 两者都是 512 维、都过一次 RMSNorm、最后 64 维都用本层同一张 RoPE 表旋转。
- attention 只要求 q·k 有意义，不要求 K 来自同一个矩阵。本层的 q 在训练中学会同时给两种 key 打分：128 个来自本层 `wkv`，512 个来自 compressor。
- Reuse 层读别的层写的 KV，也是同样的道理。

和 V3 比：V3 每层只有一个 `wkv_a`，一份 latent cache 同时覆盖近处和远处。V4.1 把"近"和"远"拆成两个 KV 来源，各用各的投影。

---

## 3. Indexer 与 CSA2

![Indexer：打分和各层分工](images/indexer.png)

### 3.1 CSA2：每层是三种模式之一

README 的说法：CSA2（Compressed Sparse Attention 2）给每个 attention 层分配 Full、Reindex、Reuse 三种静态模式之一，让多层共用主 KV 和 indexer K，并复用 top-K 稀疏下标。L0、L1 只有滑窗。

| 模式 | 层 | compressor | indexer | 压缩 KV 和 index K | top-512 |
|---|---|---|---|---|---|
| SWA | L0、L1（以及 DSpark 3 层） | 无 | 无 | 无 | 无，只看滑窗 |
| Full | L2、L8、L14（ratio 2）；L20（ratio 1） | 有 | 有，自己产生 index K | 自己写 | 自己选 |
| Reindex | L24、L28、L32、L36 | 无 | 有，只有 `wq_b`、`weights_proj` | 读 L20 的 | 在 L20 的候选池里重选 |
| Reuse | 其余 30 层 | 无 | 无 | 读本组 Full 层的 | 复用最近一次选出的 |

谁写、谁读见 [images/kv_layers.png](images/kv_layers.png)。

### 3.2 Compressor（只有 Full 层有）

- **ratio 2（L2、L8、L14）**：相邻 2 个 token 合成 1 个 latent，组内 2 个 token 之间逐通道做 softmax 加权，FP32：

$$\text{latent}_j = \mathrm{norm}\Big(\sum_{i\in\{2j,\,2j+1\}} \mathrm{softmax}_i\big(\texttt{wgate}\,x_i\big)\odot\texttt{wkv}\,x_i\Big),\qquad \texttt{wkv},\ \texttt{wgate}\in\mathbb{R}^{512\times 5120}$$

- **ratio 1（L20）**：$\text{latent}_t = \mathrm{norm}(\texttt{wkv}\,x_t)$，没有 gate，就是逐 token 投影。
- **latent 有两个用途。** 加 RoPE 之前，送进 indexer 的 `wk` 算 index K。然后最后 64 维加 RoPE、量化成 FP4，写进 `compress_kv_cache`。第 j 个 latent 用组内第一个 token 的位置 j × ratio 做 RoPE。
- **decode 时**，ratio 2 的层先把 token 存在 `kv_state`、`score_state` 里，凑满 2 个才产生 1 个 latent。一组 token 全部过去之后，这个压缩位置才对后面的 query 可见。

### 3.3 Indexer 怎么打分

$$\mathrm{score}_{s,t} = \sum_{h=1}^{32} w_{s,h}\cdot\mathrm{ReLU}\big(q_{s,h}\cdot K_t\big)$$

| 量 | 从哪来 | 形状 |
|---|---|---|
| $q_{s,h}$ | attention 的 `qr`（q_lora，1280 维）经 `indexer.wq_b` [32 × 128, 1280]，最后 64 维加 RoPE，FP4 | [s, 32, 128] |
| $w_{s,h}$ | attention 的输入 x 经 `weights_proj` [32, 5120]，再乘 $128^{-1/2}\cdot 32^{-1/2}$ | [s, 32] |
| $K_t$ | Full 层加 RoPE 之前的 latent 经 `wk` [128, 512] → `k_norm` → RoPE，FP4，存在 `k_cache` | [t, 128] |

```python
q = indexer.wq_b(qr).view(b, s, 32, 128)                         # [b, s, 32, 128]
apply_rotary_emb(q[..., -64:], freqs_cis[start_pos:end_pos])
weights = indexer.weights_proj(x) * (128 ** -0.5 * 32 ** -0.5)    # [b, s, 32]
index_k = k_cache[:b, : end_pos // ratio]                        # [b, t, 128]，t = end_pos / ratio
score = einsum("bshd,btd->bsht", q, index_k)                     # [b, s, 32, t]
score = (score.relu() * weights[..., None]).sum(dim=2)           # [b, s, t]
score[还没凑齐的组] = -inf                                         # 因果
topk_idxs = score.topk(512).indices.sort(dim=-1).values          # [b, s, 512]，按位置排序
```

几点说明：

- 32 个头共用一个 K（类似 MQA），用 ReLU 后加权求和，不做 softmax。它只负责排序，不参与 attention 的数值。
- 打分形式与 DeepSeek-V3.2 的 lightning indexer 相同；V4.1 是在压缩后的位置上打分，q、K 都量化成 FP4。
- **计算量**：每个 query 约 32 × 128 × t 次乘加；attention 本身约 64 × (512 + 512) × 640 ≈ 42M 次。t 超过约 1 万时，indexer 比 attention 还贵。这就是 decoder 需要下面的分层选择的原因。

### 3.4 分层选择（Hierarchical Sparse Indexer）

README 的说法：在 decoder 里，后面的索引层被限制在第一个 Full 层构造的候选池内，使更深层的 indexer 开销与上下文长度无关。

- **第一级：L20。**
  - 对全部 t 个位置打分。
  - 每 8 个位置一块，块分 = 块内最高分。含最新位置的那块可能没填满，总是保留。
  - 每个 query 留 2048 块，展开成候选池：一个 bool 掩码，最多 16384 个位置。
  - L20 自己的 top-512 在全部位置上选。它们本来就落在这 2048 块里：含 top-512 位置的块最多 512 个，块分都高于其他块。
- **第二级：L24、L28、L32、L36。**
  - 用本层自己的 `wq_b`、`weights_proj`，K 仍是 L20 的 index K。
  - 只在候选池里打分，重选 top-512。
  - 参考实现为了简单，仍先对全部位置打分再屏蔽；按设计只需要对 16384 个位置打分。
- **Reuse 层**直接复用最近一次选出的 top-512。
- **encoder 没有候选池**：L2、L8、L14 各自在本组 S/2 个压缩位置上选。

### 3.5 KV cache 的账

随上下文增长、需要长期保存的全局 KV，每 token：

| 层 | 压缩 KV | index K | 摊到每 token |
|---|---|---|---|
| L2、L8、L14（每 2 个 token 一个） | 512 × FP4 + 32 个 E4M3 scale = 288 B | 128 × FP4 + 4 个 E8M0 scale = 68 B | 3 × (288 + 68) / 2 = 534 B |
| L20（每个 token 一个） | 288 B | 68 B | 356 B |
| 合计 | | | **890 B** |

- 另外每层有自己的滑窗 KV（最近 128 个 token，FP8）。每个序列固定约 40 × 128 × 512 B ≈ 2.6 MB，不随上下文增长。
- 对比 V3：每 token 61 层 × 576 × 2 B ≈ 70 KB（BF16），约是 V4.1 全局 KV 的 79 倍。
- README 的数字：890 B 约是 DeepSeek-V4-Flash 的 1/4；再配合 SWA Bounded Replay（不持久化滑窗 KV），持久化的 KV cache 约是 V4-Flash 的 1/8。

---

## 4. V4.1-Flash 的其他新结构

### 4.1 CED：因果的 encoder-decoder

- 40 层 = 20 层 encoder（L0–19）+ 20 层 decoder（L20–39）。所有层都是因果的，生成方式仍和 decoder-only 一样。
- decoder 的全局 KV 不是由各 decoder 层自己的 hidden state 产生的，而是 L20 的 compressor 把 encoder 输出逐 token 投影出来的（ratio 1）。decoder 各层自己只有 128 个 token 的滑窗 KV。
- 所以 prompt 里离结尾较远的 token 只需要过 encoder，再经 L20 compressor 写全局 KV。README：prefill 每 token 只激活约 8B 参数，decode 约 16B。
- **SWA Bounded Replay**：滑窗 KV 不持久化，需要时只重放最近 n_win（= 128）个 token 来重建。
  - sglang 在 prefill 时也这样做：decoder 只算最后 128 个 token。
  - 这样与完整 prefill 数值上不完全相同：最早的几个尾部 token，滑窗被截断。可以用 `--no-enable-decoder-swa-bounded-replay` 关闭。
- 图：[images/kv_tokens.png](images/kv_tokens.png)。

### 4.2 Single-Pass mHC

![一层 Block](images/block.png)

- 残差流有 4 份：[s, 4, 5120]。每个子层（attention、MoE）这样接：
  1. **算系数**：$\text{mixes} = \texttt{hc\_fn}\cdot\mathrm{flatten}(x)/\mathrm{RMS}(x)$，`hc_fn` [24, 20480]。得到：
     - pre [4]（sigmoid）；
     - post [4]（2 × sigmoid）；
     - comb [4, 4]（每行 softmax 后做 20 次 Sinkhorn，近似双随机矩阵）。
  2. **合成 1 份进子层**：$x_{in} = \sum_c \text{pre}_c\,x_c$ → norm → 子层 → y。
  3. **写回 4 份**：$x'_c = \text{post}_c\,y + \sum_j \text{comb}_{j,c}\,x_j$。
- **Single-Pass**：一次 `hc_fn` 投影同时给出本子层写回用的 post、comb，和下一个子层合并用的 pre。所以每个子层只做一次投影。README 提到有配套的 Mega-mHC kernel。
- V3 是普通残差 $x + f(\mathrm{norm}(x))$。
- **开销**：每 token 每个子层只有 24 × 20480 ≈ 0.5M 次乘加；但残差流是 4 份，激活的读写量是普通残差的 4 倍。

### 4.3 MoE

| | DeepSeek-V3 | DeepSeek-V4.1-Flash |
|---|---|---|
| routed / shared | 256 / 1 | 384 / 1 |
| 每 token 选 | 8 | 6 |
| 打分 | sigmoid；分 8 组，只在 4 组里选 | sqrt(softplus)，不分组 |
| 选专家用的 bias | 有（noaux_tc） | 有；图像 token 用另一组 `bias_vl` |
| 路由权重缩放 | 2.5 | 1.5 |
| moe_inter_dim | 2048 | 2304 |
| dense 层 | 前 3 层 | 无，40 层都是 MoE |
| 权重精度 | FP8 | routed FP4，shared FP8 |
| SwiGLU | 不截断 | up 截到 [−10, 10]，gate 上限 10 |

DSpark 层的 MoE 是 128 个 routed expert 选 3 个。

### 4.4 Engram（条件记忆）

- **位置**：在 L1、L14 的 block 之前。按 token 查表，选哪几行不依赖 hidden state。
- **查哪几行**：token id 先归一化（大小写、空格等合并，129280 → 99092 个 id）。对以每个位置结尾的 2、3、4-gram 各算 8 个哈希，得到 24 个行号。
- **表的大小**：两层的表分别有 384,006,168 和 384,016,682 行，每行 256 维 FP8，合计约 1966 亿参数（README 写作 196B）。
- **怎么用查到的向量**：24 行拼成 6144 维 → `wkv` [25600, 6144] → 4 个 key（每份残差流一个）+ 1 个共用的 value。
- **门控**：$g_c = \sigma\big(\mathrm{sign}(d_c)\sqrt{|d_c|}\big)$，$x_c \mathrel{+}= g_c\cdot\text{value}$。其中 $d_c$ 是第 c 份残差流与第 c 个 key 归一化后的点积。
- **开销**：每 token 每层随机读 24 × 256 B = 6 KB 的表，再做一次 25600 × 6144 ≈ 157M 乘加的 GEMM。

### 4.5 DSpark 投机解码

- **规模**：3 层（checkpoint 里的 mtp.0–2），一次草拟 5 个 token。
- **输入**：
  - 主模型 L37、L38、L39 的输入（4 份取平均），取最近 P ≤ 128 个位置，拼成 15360 维，经 `main_proj` [5120, 15360] 和 norm 得到 main_x；
  - 草稿块：[刚采样的 token, noise × 4] 的 embedding。
- **每层**：结构同 Block。
  - attention 只有滑窗：KV = wkv(main_x) 的 P 个 + 块内 5 个，块内互相可见；
  - MoE 是 128 个 expert 选 3 个，加 shared expert。
- **输出**：
  - 和主模型共用 `lm_head`，一次得到 5 个位置的 logits；
  - 逐个加上前一个草稿 token 的 Markov 偏置再采样，所以是半自回归。Markov 偏置是一个低秩 bigram：embed [129280, 256] + head [129280, 256]；
  - confidence head [1, 5120 + 256] 给每个草稿 token 一个置信度，用来安排验证（README：confidence-scheduled verification）。
- V3 的 MTP 是 1 层，一次预测 1 个额外的 token。

### 4.6 视觉

- DeepSeek-ViT：32 层，1024 维，16 头，patch 14，2D RoPE，整张图内双向注意力。
- aligner：3×3 相邻 patch 拼成 9216 维 → 两层 MLP（GELU）→ 5120 维，替换输入序列里的图像 token。
- MoE 的 gate 对图像 token 用 `bias_vl`。

---

## 5. 总表

| | DeepSeek-V3 | DeepSeek-V4.1-Flash |
|---|---|---|
| 参数量 | 671B，每 token 激活 37B | 主干 552B，Engram 表约 196B；每 token 激活 prefill 8B、decode 16B |
| 层数、hidden | 61 层（前 3 层 dense），7168 | 40 层（20 encoder + 20 decoder，全部 MoE），5120 |
| attention | MLA，128 头，看前面全部位置 | 64 头共用 1 个 512 维 KV 头；CSA2：滑窗 128 + 压缩 KV 中选 512 |
| 全局 KV cache / token | ≈ 70 KB（BF16） | 890 B |
| 残差 | 普通残差 | mHC，4 份残差流 |
| MoE | 256 + 1，选 8，sigmoid，分组路由，×2.5 | 384 + 1，选 6，sqrt(softplus)，不分组，×1.5 |
| 条件记忆 | 无 | Engram（L1、L14） |
| 投机解码 | MTP，1 层 | DSpark，3 层，一次 5 个 |
| 多模态 | 无 | DeepSeek-ViT + aligner |
| 上下文 | 128K | 1M |
| 权重精度 | FP8（128 × 128 块） | FP8（32 × 32 块，UE8M0 scale）；routed expert FP4 |

图由 [images/draw.py](images/draw.py) 生成：`python images/draw.py <NotoSansSC 字体目录>`。
