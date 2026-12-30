# DeepSeek-V4.1-Flash 模型结构（简明版）

资料来源：模型目录 `/dev/shm/DeepSeek-V4.1-Flash` 中的三份文件：`config.json`、`README.md` 和参考实现 `inference/model.py`。

本目录的内容：

| 文件 | 内容 |
|---|---|
| 本文 | 先讲整体结构，再讲一层 Block 内部 |
| [mla_and_new_structures.md](mla_and_new_structures.md) | MLA 的吸收原理（以 V3 为例）、V3 与 V4.1 attention 的区别、indexer 与 CSA2、CED / mHC / MoE / Engram / DSpark 等新结构 |
| [dsv41_flash.py](dsv41_flash.py) | 照 [llama.py](llama.py) 和 [mla.py](mla.py) 写法的伪代码：开头是 config 节选，40 层按顺序写出，每种层类型都展开，每步标形状，attention 和 V3 的 MLA 对照（不可运行） |
| [model_annotated.py](model_annotated.py) | 参考实现的精简注释版，每个模块都标了输入输出形状。`python model_annotated.py` 用小配置跑一遍前向 |
| [images/draw.py](images/draw.py) | 生成本文的图：`python images/draw.py <NotoSansSC 字体目录>` |

## 1. 一句话

DeepSeek-V4.1-Flash 是一个多模态 MoE，整体仍是因果语言模型：

- **规模**：40 层，hidden 5120。
- **层的划分（CED）**：L0–19 叫 encoder，L20–39 叫 decoder。所有层都是因果注意力。
- **残差流（mHC）**：一直保存 4 份拷贝。
- **注意力（CSA2）**：每层看 128 个 token 的滑窗，再加跨层共享的压缩稀疏 KV。
- **FFN**：每层都是 MoE，384 个 routed expert 选 6 个，外加 1 个 shared expert。
- **附加部分**：Engram 查表记忆（L1、L14）、DSpark 投机解码头（3 层）、视觉编码器。

## 2. 整体结构

![overview](images/overview.png)

```
input_ids [B, S]（图像位置的 id 都是 image_token_id 129264）
  embed，图像位置换成 ViT + aligner 的输出         -> [B, S, 5120]
  复制成 4 份（mHC 残差流）                        -> [B, S, 4, 5120]
  L0 … L19（encoder）、L20 … L39（decoder）        -> [B, S, 4, 5120]
      L1、L14 进 Block 之前先加 Engram
  4 份合成 1 份 -> norm -> head                    -> logits [B, 129280]
DSpark：读 L37–39 的输入，一次草拟 5 个 token
```

| 项 | 值 |
|---|---|
| 层数 | 40，另有 3 层 DSpark |
| hidden | 5120 |
| 注意力 | Q 有 64 个头 × 512 维，其中后 64 维做 RoPE；KV 只有 1 个头，K = V；滑窗 128 |
| MoE | 384 个 routed expert 选 6 个，加 1 个 shared expert；中间维 2304 |
| 词表、上下文 | 词表 129280；上下文 1M（YaRN：原始 64K × 16） |
| 参数 | 主干 552B，其中 routed expert 占 543.6B<br>Engram 表 196.6B，DSpark 14.2B，ViT 0.5B |
| 每 token 激活参数 | prefill 约 8B，decode 约 16B |
| 权重格式 | dense 层：FP8 E4M3，32×32 块，UE8M0 scale<br>routed expert：FP4（MXFP4） |

### 2.1 Encoder 和 Decoder（CED）

- **它不是 T5 那样的 encoder**：
  - 没有双向注意力，也没有 cross-attention。
  - 生成出来的 token 同样要经过 L0–19。
- **区别只在长程 KV 从哪里来**：
  - decoder 的长程 KV 只来自 L20 的 compressor：它把 encoder 的输出（即 L20 的输入）逐 token 投影成一份全局 KV，L20–39 共用。
  - decoder 各层自己的 KV 只保留最近 128 个 token 的滑窗。
- **结果**：
  - prefill 时，离末尾超过 128 的 token 在上半 20 层算出的东西，以后的 decode 都读不到：
    - 远处上下文走 L20 的全局 KV，它只依赖 encoder 输出；
    - decoder 的滑窗只看最近 128 个位置。
  - 所以推理引擎只让最后 128 个 token 过 L20–39，这就是"prefill 每 token 约 8B"。
  - 这是近似，官方 README 叫 SWA Bounded Replay：重算的这 128 个 token 在 decoder 层的滑窗不往前读，第一个只看得到自己。
    - sglang 默认打开，开关说明写明与完整 prefill 数值上不等价。
    - 需要 prompt logprob 的请求会把整段 prompt 都过一遍 decoder；也可以用 `--no-enable-decoder-swa-bounded-replay` 关掉。
  - decode 时，每个 token 都过全部 40 层，约 16B。

### 2.2 每层的注意力模式（CSA2）

每层的注意力都由两部分组成：

1. 自己最近 128 个 token 的滑窗 KV；
2. 压缩 KV 中由 indexer 选出的 512 个位置。

压缩 KV 和 indexer 结果在层与层之间共享，因此分成下表几种模式：

| 层 | 模式 | 压缩比 | 做什么 |
|---|---|---|---|
| L0、L1 | SWA | — | 只有滑窗 |
| L2、L8、L14 | Full | 2 | 每 2 个 token 压成一个 latent；有自己的 indexer，并产生 index K |
| L3–7、L9–13、L15–19 | Reuse | 2 | 直接用前面最近的 Full 层的压缩 KV 和 top-K |
| L20 | Full | 1 | 对 encoder 输出逐 token 投影，得到 decoder 的全局 KV。它的 indexer 先选 2048 个候选块（每块 8 个位置） |
| L24、28、32、36 | Reindex | 1 | 用 L20 的 KV 和 index K，在 L20 的候选块里自己重新选 top-512 |
| 其余 decoder 层 | Reuse | 1 | 用 L20 的 KV 和最近一次选出的 top-K |
| DSpark 3 层 | SWA | — | 只有滑窗 |

每 token 的全局 KV cache 是 890 B：

- 每个压缩 latent 存 FP4 E2M1，每 16 个通道一个 E4M3 scale：256 + 32 = 288 B。
- 每个 index K 存 FP4，每 32 个通道一个 E8M0 scale：64 + 4 = 68 B。
- encoder 的 3 个 Full 层压缩比为 2：3 × (288 + 68) / 2 = 534 B。
- L20 压缩比为 1：288 + 68 = 356 B。

滑窗 KV 有固定上限，不随上下文增长，所以不计入。`model_annotated.py` 里的 `kv_cache_bytes_per_token()` 按这个方法算出来正好是 890。

### 2.3 KV cache 的依赖关系

**按层看：每份 KV 由谁写、谁读。**

![kv_layers](images/kv_layers.png)

- 每层都有自己的滑窗 KV：最近 128 个 token，FP8。
- 压缩 KV 和 index K 只由 4 个 Full 层写（L2、L8、L14、L20），同组的层共用。
- top-K 由带 indexer 的层算，其余层复用。
- decoder 的全局 KV 由 L20 的 compressor 从 encoder 输出投影得到，L20–39 都读它。

**按 token 看：prefill 算哪些，decode 读哪些。**

![kv_tokens](images/kv_tokens.png)

- **prefill**：
  - 所有 token 都过 encoder，写 encoder 的压缩 KV；并经 L20 的 compressor 写全局 KV。
  - decoder 只算最后 128 个 token，写各层的滑窗 KV。
- **decode**：新 token 读四种 KV：
  - encoder 各层的滑窗；
  - encoder 的压缩 KV（indexer 选 512 个）；
  - decoder 各层的滑窗；
  - decoder 的全局 KV（indexer 选 512 个）。
- **红线**：重算的最后 128 个 token 在 decoder 层的滑窗不读红线左边，所以与完整 prefill 数值上不完全相同（见 2.1 节）。

## 3. 一层 Block

![block](images/block.png)

### 3.1 mHC：子层怎么接

残差流 x 的形状是 [S, 4, 5120]。Attention 和 MoE 两个子层都按下面的方式接入：

```
(pre, post, comb) = hc_split_sinkhorn(hc_fn · x)     hc_fn: [24, 20480]，24 = 4 + 4 + 4×4
y     = 子层(norm(Σ_c pre[c] · x[c]))                [S, 5120]
x′[c] = post[c] · y + Σ_j comb[j, c] · x[j]          [S, 4, 5120]
```

- pre、post、comb 都由残差流本身算出，每个 token 各不相同。
- comb 经过 20 轮 Sinkhorn，成为近似的双随机矩阵。
- **Single-Pass**：一次投影算出的 pre 留给下一个子层用。

### 3.2 Attention：[S, 5120] → [S, 5120]

| 步骤 | 运算 | 输出 |
|---|---|---|
| Q | `wq_a` [1280, 5120] → `q_norm` → `wq_b` [32768, 1280]；后 64 维做 RoPE | q [S, 64, 512] |
| 滑窗 KV | `wkv` [512, 5120] → `kv_norm`；后 64 维做 RoPE；K = V | kv [S, 512] |
| 压缩 KV（Full 层） | `compressor`：<br>• 压缩比 2：`wkv`、`wgate` [512, 5120]，组内逐通道 softmax 加权<br>• 压缩比 1：逐 token 投影 | [S/r, 512] |
| indexer（Full、Reindex 层） | `wq_b` [4096, 1280]、`weights_proj` [32, 5120]；Full 层另有 `wk` [128, 512]<br>score = Σ_h relu(q_h · k) · w_h | 每个 query 选 512 个位置 |
| 注意力 | 每个 query 看 ≤ 128 + 512 个位置；64 个头共用 KV；每个头一个 `attn_sink` | o [S, 64, 512] |
| 输出 | o 去掉 RoPE → 分 8 组，每组 `wo_a` [1024, 4096] → `wo_b` [5120, 8192] | [S, 5120] |

RoPE 的设置：

- 有压缩 KV 的层：theta 160000，加 YaRN。
- 只有滑窗的层：theta 10000，不加 YaRN。

### 3.3 MoE：[S, 5120] → [S, 5120]

```
score = sqrt(softplus(x · gate.weightᵀ))      [S, 384]
选 score + bias 最大的 6 个（图像 token 用 bias_vl）；bias 只影响选谁
w = 选中的 score 归一化 × 1.5
y = Σ_e w_e · w2_e(SiLU(w1_e x) · w3_e x) + shared(x)
```

- 截断：w1 的输出（gate）只截上限 10，w3 的输出（up）截到 ±10。
- 维度：routed expert 和 shared expert 都是 5120 → 2304 → 5120。
- 精度：routed expert 是 FP4，shared expert 是 FP8。

## 4. 其他部分

| 部分 | 位置 | 输入 → 输出 |
|---|---|---|
| Engram | L1、L14 的 Block 之前 | 1. 以当前 token 结尾的 2/3/4-gram，各用 8 个哈希查表，共 24 行 × 256 维（FP8 表，两层合计 196.6B 参数）<br>2. 拼成 6144 维 → `wkv` [25600, 6144] → 4 个 key（每份残差流一个）+ 1 个 value<br>3. 每份残差流加上 gate · value，gate = sigmoid(带符号开方(归一化的 ⟨x, key⟩)) |
| DSpark | 主干之后（mtp.0–2） | 1. L37–39 的输入拼成 [S, 15360] → `main_proj` → main_x<br>2. 输入块 [token, noise × 4] 经过 3 层 Block：滑窗看 main_x 和块内全部位置；MoE 128 选 3<br>3. 输出 5 个位置的 logits，逐个加上 Markov 偏置（rank 256）后采样，得到 5 个草稿和置信度 |
| 视觉 | embed 之前 | 1. 14×14 patch → ViT：32 层，1024 维，双向注意力，2D RoPE<br>2. 3×3 个 patch 拼成 9216 维 → aligner（2 层 MLP）→ 5120，填进序列里的图像位置 |

## 5. dense FP8 GEMM 一览（单卡完整形状）

| GEMM | [N, K] | 出现在哪些层 |
|---|---|---|
| `wq_a` ‖ `wkv`（可以合并成一个 GEMM） | [1280 + 512, 5120] | 40 层 |
| `wq_b` | [32768, 1280] | 40 层 |
| `wo_a`（8 组块对角） | 8 × [1024, 4096] | 40 层 |
| `wo_b` | [5120, 8192] | 40 层 |
| `indexer.wq_b` | [4096, 1280] | 8 层（L2/8/14/20/24/28/32/36） |
| `engram.wkv` | [25600, 6144] | 2 层（L1、L14） |
| `shared_experts.w1` ‖ `w3`、`w2` | [4608, 5120]、[5120, 2304] | 40 层 |
| `mtp.0.main_proj` | [5120, 15360] | DSpark |

压缩器（`compressor.wkv` / `wgate`）、`indexer.weights_proj`、`indexer.wk`、gate、`hc_fn` 是 BF16 或 FP32 的小矩阵。routed expert 是 FP4。

## 6. 读代码

[model_annotated.py](model_annotated.py) 的模块与参考实现一一对应，参数名与 checkpoint 相同。

**建议阅读顺序**：

1. `Transformer.forward`
2. `Block`：mHC
3. `Attention`：先看 `Compressor`、`Indexer`、`sparse_attn`
4. `MoE`
5. `Engram`、`Transformer.draft`（DSpark）、`ViT` / `Aligner`

**与参考实现的差别**：

- 只做单卡、整段 prefill；没有 KV cache 和 decode。
- 不量化，量化的位置在注释里标出。
- prefill 时为简单起见，40 层全部都算，没有跳过 decoder。

**运行 `python model_annotated.py`**，它会：

1. 打印真实配置的 43 层模式（与 2.2 节的表一致）；
2. 打印每 token 的全局 KV cache，结果为 890 B；
3. 打印由质数布局算出的 Engram 表行数，与 config 一致；
4. 用小配置依次跑主模型、DSpark、视觉路径，并检查 `sparse_attn` 与带滑窗掩码的普通注意力结果相同。
