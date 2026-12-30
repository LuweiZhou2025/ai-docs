"""DeepSeek-V4.1-Flash 模型结构：注释精简版（用来读懂结构，不用于推理）。

由模型目录 inference/ 下的 model.py、engram.py、vision.py 精简而来（MIT License，
Copyright (c) 2023 DeepSeek）。与原实现的区别：
- 单卡，整段序列一次 prefill；没有 KV cache、decode 路径和张量并行；
- 不做 FP8 / FP4 量化，原实现量化的位置在注释里标出；
- 语言模型部分的参数名与 checkpoint 相同（layers.{i}.attn.wq_a、ffn.experts.{e}.w1 ……）。

形状记号（括号里是 V4.1-Flash 的值）：
  B batch    S 序列长度    D hidden (5120)    C 残差流份数 hc_mult (4)    V 词表 (129280)
  H 头数 (64)    hd 头维 (512，最后 r = 64 维做 RoPE)    Rq q_lora_rank (1280)
  G 输出分组 (8)    Ro o_lora_rank (1024)    W 滑动窗口 (128)
  Hi / di indexer 头数 / 头维 (32 / 128)    K index_topk (512)
  E / k routed expert 数 / 每 token 选几个 (384 / 6)    I expert 中间维 (2304)
  n 压缩位置数 (S // ratio)    T 每个 query 看的位置数 (≤ W + K)    N = B·S（MoE 里展平的 token 数）
  L / P DSpark 草稿块长度 (5) / 它看的主模型位置数 (≤ W)
注释里 "a -> b" 表示这一步把形状 a 变成 b，"‖" 表示拼接。

python model_annotated.py：先打印真实配置的层模式和每 token 的 KV cache，再用很小的配置跑一遍。
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Config:
    """默认值就是 V4.1-Flash（inference/config.json）。"""

    vocab_size: int = 129280
    dim: int = 5120
    n_layers: int = 40  # L0–19 encoder，L20–39 decoder
    n_heads: int = 64
    head_dim: int = 512
    rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    # 每层一个（含 3 个 DSpark 层）：0 只有滑窗；2 每 2 个 token 压成 1 个；1 每个 token 一个
    compress_ratios: tuple = (0, 0) + (2,) * 18 + (1,) * 20 + (0,) * 3
    kv_source_layers: tuple = (2, 8, 14, 20)  # 自己产生压缩 KV 的层
    index_source_layers: tuple = (2, 8, 14, 20, 24, 28, 32, 36)  # 自己跑 indexer 的层
    candidate_source_layer: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    original_seq_len: int = 65536  # YaRN
    rope_factor: float = 16.0
    beta_fast: int = 32
    beta_slow: int = 1
    norm_eps: float = 1e-20
    n_routed_experts: int = 384
    n_activated_experts: int = 6
    moe_inter_dim: int = 2304
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_layer_ids: tuple = (1, 14)
    engram_num_embeddings: tuple = (384006168, 384016682)
    engram_max_ngram_size: int = 4
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_vocab_size: int = 16000000
    engram_compressed_vocab_size: int = 99092
    engram_pad_id: int = 2
    n_mtp_layers: int = 3
    dspark_block_size: int = 5
    dspark_noise_token_id: int = 128799
    dspark_target_layer_ids: tuple = (37, 38, 39)
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 128
    dspark_n_activated_experts: int = 3
    vision_n_layers: int = 32
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_downsample_ratio: int = 3
    vision_rope_theta: float = 10000.0


def layer_mode(cfg: Config, i: int) -> str:
    """第 i 层的注意力模式（README 里的 CSA2：Full / Reindex / Reuse）。"""
    if cfg.compress_ratios[i] == 0:
        return "SWA"  # 只有滑动窗口：L0、L1 和 DSpark 层
    if i in cfg.kv_source_layers:
        return "Full"  # 自己压缩 KV、自己产生 index K、自己选 top-K
    if i in cfg.index_source_layers:
        return "Reindex"  # 用前面 Full 层的压缩 KV 和 index K，自己重新选 top-K
    return "Reuse"  # 压缩 KV 和 top-K 都用前面层的


# ---------------------------------------------------------------- 基础运算


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):  # [..., dim] -> [..., dim]
        y = x.float()  # [..., dim]
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)  # 除以 RMS [..., 1] -> [..., dim]
        return (self.weight * y).to(x.dtype)  # 逐通道乘 weight [dim] -> [..., dim]


@lru_cache(16)
def precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow):
    """-> [seqlen, dim/2] 复数 e^{i·pos·freq}。original_seq_len > 0 时用 YaRN：低频维除以 factor。"""
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))  # [dim/2]
    if original_seq_len > 0:

        def corrected_dim(rotations):
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        # [dim/2]：为 0 的维保持原频率，为 1 的维除以 factor
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        freqs = freqs / factor * ramp + freqs * (1 - ramp)  # [dim/2]
    angles = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)  # [seqlen] ⊗ [dim/2] -> [seqlen, dim/2]
    return torch.polar(torch.ones_like(angles), angles)  # 复数 [seqlen, dim/2]


def rope_tail(x, freqs_cis, r, inverse=False):
    """只对最后 r 维做 RoPE（相邻两维当一个复数）。x: [B, S, e] 或 [B, S, h, e]，freqs_cis: [S, r/2]。"""
    # 后 r 维两两一组当复数：[..., r] -> [..., r/2, 2] -> 复数 [..., r/2]
    t = torch.view_as_complex(x[..., -r:].float().unflatten(-1, (-1, 2)))
    f = freqs_cis.conj() if inverse else freqs_cis  # [S, r/2]；取共轭就是反向旋转
    f = f.view(1, t.size(1), *([1] * (t.ndim - 3)), t.size(-1))  # [1, S, r/2] 或 [1, S, 1, r/2]，对 B、h 广播
    # 前 e - r 维不变 ‖ 旋转后的 r 维（复数 [..., r/2] -> [..., r]）-> 与 x 同形
    return torch.cat([x[..., :-r], torch.view_as_real(t * f).flatten(-2).to(x.dtype)], dim=-1)


def sparse_attn(q, kv, attn_sink, idxs, scale):
    """每个 query 只看 idxs 列出的 KV 位置（-1 是空位）；K 和 V 是同一个向量。

    q: [B, S, H, hd]，kv: [B, M, hd]（M 个 KV 位置），idxs: [B, S, T]，attn_sink: [H] -> o: [B, S, H, hd]
    attn_sink 相当于多一个 logit = attn_sink[h]、value = 0 的位置，只进 softmax 的分母。
    """
    B, S, H, hd = q.shape
    gather_idx = idxs.clamp(min=0).long().unsqueeze(-1).expand(-1, -1, -1, hd)  # [B, S, T] -> [B, S, T, hd]
    # kv [B, M, hd] 广播成 [B, S, M, hd]，每个 query 按自己的下标取 -> [B, S, T, hd]（-1 先取第 0 个，下面屏蔽）
    sel = torch.gather(kv.unsqueeze(1).expand(B, S, -1, hd), 2, gather_idx).float()
    # q [B, S, H, hd] · sel [B, S, T, hd] -> logits [B, S, H, T]
    logits = torch.einsum("bshd,bstd->bsht", q.float(), sel) * scale
    logits = logits.masked_fill((idxs < 0).unsqueeze(2), float("-inf"))  # 空位 -> -inf，仍是 [B, S, H, T]
    sink = attn_sink.float().view(1, 1, H, 1).expand(B, S, H, 1)  # [H] -> [B, S, H, 1]
    # [B, S, H, T] ‖ sink -> [B, S, H, T + 1] 上做 softmax，再去掉 sink 那一列 -> p [B, S, H, T]
    p = torch.cat([logits, sink], dim=-1).softmax(-1)[..., :-1]
    return torch.einsum("bsht,bstd->bshd", p, sel).to(q.dtype)  # p [B, S, H, T] · sel [B, S, T, hd] -> [B, S, H, hd]


def window_idxs(S, W):
    """prefill 时第 i 个 query 看 [i-W+1, i]（含自己）-> [S, min(S, W)]，-1 表示序列开始之前。"""
    i = torch.arange(S).unsqueeze(1)  # [S, 1]
    idx = (i - W + 1).clamp(min=0) + torch.arange(min(S, W))  # [S, 1] + [min(S, W)] -> [S, min(S, W)]
    return torch.where(idx > i, -1, idx)  # 超过自己的位置 -> -1，[S, min(S, W)]


class Shared:
    """各层往下传、不重复计算的东西（原实现的 SharedAttentionRuntime）。"""

    def __init__(self):
        self.compress_kv = None  # [B, n, hd]：最近一个 Full 层的压缩 KV（已加 RoPE）
        self.index_k = None  # [B, n, di]：最近一个 Full 层的 index K
        self.topk_idxs = None  # [B, S, ≤K]：最近一个 indexer 选出的压缩位置
        self.candidates = None  # [B, S, n] bool：L20 选出的候选块


# ---------------------------------------------------------------- Attention


class Compressor(nn.Module):
    """把每 ratio 个连续 token 压成一个 latent，只有 Full 层有。

    x: [B, S, D] -> latent: [B, S // ratio, hd]（未加 RoPE；原实现中不满一组的尾巴留到 decode 再压）
    ratio 1：latent = norm(wkv(x))，即逐 token 投影。L20 用它把 encoder 输出投影成 decoder 的全局 KV。
    ratio 2：组内两个 token 的 wkv(x) 按 wgate(x) 逐通道做 softmax 加权求和，再 norm（FP32）。
    """

    def __init__(self, cfg: Config, ratio: int):
        super().__init__()
        self.ratio = ratio
        self.wkv = nn.Linear(cfg.dim, cfg.head_dim, bias=False)  # [hd, D]，BF16
        if ratio > 1:
            self.wgate = nn.Linear(cfg.dim, cfg.head_dim, bias=False)  # [hd, D]，BF16
        self.norm = RMSNorm(cfg.head_dim, cfg.norm_eps)

    def forward(self, x):  # x: [B, S, D]
        if self.ratio == 1:
            return self.norm(self.wkv(x))  # [B, S, D] -> wkv -> [B, S, hd] -> norm -> [B, S, hd]
        n = x.size(1) // self.ratio
        x = x[:, : n * self.ratio].float()  # [B, S, D] -> [B, n·ratio, D]，去掉不满一组的尾巴
        kv = self.wkv(x).unflatten(1, (n, self.ratio))  # wkv -> [B, n·ratio, hd] -> [B, n, ratio, hd]
        score = self.wgate(x).unflatten(1, (n, self.ratio))  # wgate -> [B, n·ratio, hd] -> [B, n, ratio, hd]
        # 组内逐通道 softmax（dim 2）后加权求和：[B, n, ratio, hd] -> [B, n, hd] -> norm -> [B, n, hd]
        return self.norm((kv * score.softmax(dim=2)).sum(dim=2))


def select_candidate_blocks(score, visible, topk_blocks, block_size):
    """L20 的第一级筛选：压缩位置每 block_size 个一块，块分 = 块内最高分，每个 query 留 topk_blocks 块。

    score: [B, S, n]（看不到的位置已是 -inf），visible: [S, 1] -> keep: [B, S, n] bool；nb = ⌈n / block_size⌉
    """
    n = score.size(-1)
    blocks = F.pad(score, (0, -n % block_size), value=float("-inf"))  # [B, S, n] -> [B, S, nb·block_size]
    blocks = blocks.unflatten(-1, (-1, block_size)).amax(-1)  # -> [B, S, nb, block_size] -> 块内最大 [B, S, nb]
    last = (visible - 1) // block_size  # [S, 1]：最新的块可能没满，总是保留
    blocks = blocks.masked_fill(torch.arange(blocks.size(-1)) == last, float("inf"))  # [B, S, nb]
    top = blocks.topk(min(topk_blocks, blocks.size(-1)), dim=-1)  # values / indices: [B, S, min(nb, 2048)]
    # 选中的块置 True（分数为 -inf 的不算）：[B, S, nb] bool
    keep = torch.zeros_like(blocks, dtype=torch.bool).scatter_(-1, top.indices, top.values > float("-inf"))
    return keep.repeat_interleave(block_size, dim=-1)[..., :n]  # [B, S, nb] -> [B, S, nb·block_size] -> [B, S, n]


class Indexer(nn.Module):
    """给每个 query 在压缩 KV 里挑 top-K 个位置。

    分数 score[s, t] = Σ_h relu(q[s, h] · k[t]) · w[s, h]
      q = wq_b(qr)：[B, S, Hi, di]；k：每个压缩位置一个 di 维向量，各头共用；w = weights_proj(x)：[B, S, Hi]
    原实现 q、k 都量化成 FP4（每 32 个一个 UE8M0 scale）。
    """

    def __init__(self, cfg: Config, layer_id: int):
        super().__init__()
        self.cfg = cfg
        self.owns_k = layer_id in cfg.kv_source_layers  # Full 层：自己产生 index K
        self.is_candidate_source = layer_id == cfg.candidate_source_layer  # L20：先选候选块
        self.uses_candidates = 0 <= cfg.candidate_source_layer < layer_id  # L24/28/32/36：只在候选块里选
        self.wq_b = nn.Linear(cfg.q_lora_rank, cfg.index_n_heads * cfg.index_head_dim, bias=False)  # [Hi·di, Rq]，FP8
        self.weights_proj = nn.Linear(cfg.dim, cfg.index_n_heads, bias=False)  # [Hi, D]，BF16
        if self.owns_k:
            self.wk = nn.Linear(cfg.head_dim, cfg.index_head_dim, bias=False)  # [di, hd]，输入是压缩 latent
            self.k_norm = RMSNorm(cfg.index_head_dim, cfg.norm_eps)

    def forward(self, x, qr, latent, freqs_cis, ratio, shared: Shared):
        """x: [B, S, D]，qr: [B, S, Rq]，latent: [B, n, hd]（Full 层才有）-> idxs: [B, S, min(K, n)]"""
        cfg, S, r = self.cfg, x.size(1), self.cfg.rope_head_dim
        if self.owns_k:
            k = self.k_norm(self.wk(latent))  # latent [B, n, hd] -> wk -> [B, n, di] -> k_norm -> [B, n, di]
            # 第 j 个 latent 的位置是 j·ratio：freqs [n, r/2]，k 仍是 [B, n, di]
            shared.index_k = rope_tail(k, freqs_cis[::ratio][: k.size(1)], r)
        index_k = shared.index_k  # [B, n, di]：Reindex 层读的是 Full 层写的
        n = index_k.size(1)
        # qr [B, S, Rq] -> wq_b -> [B, S, Hi·di] -> [B, S, Hi, di]
        q = self.wq_b(qr).unflatten(-1, (cfg.index_n_heads, cfg.index_head_dim))
        q = rope_tail(q, freqs_cis[:S], r)  # [B, S, Hi, di]
        # x [B, S, D] -> weights_proj -> 每个头的权重 [B, S, Hi]
        w = self.weights_proj(x) * (cfg.index_head_dim**-0.5 * cfg.index_n_heads**-0.5)
        score = torch.einsum("bshd,btd->bsht", q, index_k).relu()  # [B, S, Hi, di] · [B, n, di] -> [B, S, Hi, n]
        score = (score * w.unsqueeze(-1)).sum(dim=2)  # 乘 w [B, S, Hi, 1] 后对头求和 -> [B, S, n]
        visible = (torch.arange(1, S + 1) // ratio).unsqueeze(-1)  # [S, 1]：一组的最后一个 token 过去后才可见
        score = score.masked_fill(torch.arange(n) >= visible, float("-inf"))  # [B, S, n]，看不到的 -> -inf
        if self.is_candidate_source:
            shared.candidates = select_candidate_blocks(  # [B, S, n] bool
                score, visible, cfg.candidate_topk_blocks, cfg.candidate_block_size
            )
        elif self.uses_candidates:
            score = score.masked_fill(~shared.candidates, float("-inf"))  # [B, S, n]，候选块之外 -> -inf
        # 取分数最高的 min(K, n) 个，再按位置排序：[B, S, n] -> [B, S, min(K, n)]
        idxs = score.topk(min(cfg.index_topk, n), dim=-1).indices.sort(dim=-1).values
        return torch.where(idxs < visible, idxs, -1)  # [B, S, min(K, n)]，看不到的 -> -1


class Attention(nn.Module):
    """x: [B, S, D] -> [B, S, D]

    Q：低秩。x -> wq_a -> q_norm -> wq_b，得到 H 个头、每头 hd 维，最后 r 维加 RoPE。
    KV：x -> wkv -> kv_norm，每个 token 只有一个 hd 维向量，同时当 K 和 V（MQA，1 个 KV 头）。
    每个 query 看的 KV 有两部分，拼起来做一次 sparse_attn：
      1) 本层自己的滑动窗口：最近 W 个 token（原实现存 FP8）
      2) 压缩 KV（compress_ratio > 0 的层）：Full 层产生，同组各层共用；indexer 选 top-K 个位置（原实现存 FP4）
    输出：o 去掉 RoPE -> 按 G 组各降到 Ro 维（wo_a，块对角）-> wo_b 回到 D。
    """

    def __init__(self, cfg: Config, layer_id: int):
        super().__init__()
        self.cfg = cfg
        self.ratio = cfg.compress_ratios[layer_id]
        backbone = layer_id < cfg.n_layers
        self.is_kv_source = backbone and layer_id in cfg.kv_source_layers
        self.is_index_source = backbone and layer_id in cfg.index_source_layers
        D, H, hd = cfg.dim, cfg.n_heads, cfg.head_dim
        self.attn_sink = nn.Parameter(torch.zeros(H))  # [H]
        self.wq_a = nn.Linear(D, cfg.q_lora_rank, bias=False)  # [Rq, D]          FP8 [1280, 5120]
        self.q_norm = RMSNorm(cfg.q_lora_rank, cfg.norm_eps)
        self.wq_b = nn.Linear(cfg.q_lora_rank, H * hd, bias=False)  # [H·hd, Rq]  FP8 [32768, 1280]
        self.wkv = nn.Linear(D, hd, bias=False)  # [hd, D]                        FP8 [512, 5120]
        self.kv_norm = RMSNorm(hd, cfg.norm_eps)
        self.wo_a = nn.Linear(H * hd // cfg.o_groups, cfg.o_groups * cfg.o_lora_rank, bias=False)  # [8192, 4096]
        self.wo_b = nn.Linear(cfg.o_groups * cfg.o_lora_rank, D, bias=False)  # [D, G·Ro]  FP8 [5120, 8192]
        self.compressor = Compressor(cfg, self.ratio) if self.is_kv_source else None
        self.indexer = Indexer(cfg, layer_id) if self.is_index_source else None
        # 有压缩 KV 的层：compress_rope_theta + YaRN；只有滑窗的层：rope_theta，不加 YaRN
        self.rope = (cfg.compress_rope_theta, cfg.original_seq_len) if self.ratio else (cfg.rope_theta, 0)

    def freqs(self, seqlen):
        c = self.cfg
        theta, orig = self.rope
        return precompute_freqs_cis(c.rope_head_dim, seqlen, orig, theta, c.rope_factor, c.beta_fast, c.beta_slow)

    def output(self, o):
        """o: [B, S, H, hd]（已去掉 RoPE）-> [B, S, D]"""
        c = self.cfg
        B, S = o.shape[:2]
        # [B, S, H, hd] -> [B, S, G, H·hd/G]：每组 8 个头 = 4096 维；原实现先量化成 FP8
        o = o.reshape(B, S, c.o_groups, -1)
        # wo_a.weight [G·Ro, H·hd/G] -> [G, Ro, H·hd/G]：每组只投影自己的头
        wo_a = self.wo_a.weight.view(c.o_groups, c.o_lora_rank, -1)
        o = torch.einsum("bsgd,grd->bsgr", o, wo_a)  # [B, S, G, H·hd/G] · [G, Ro, H·hd/G] -> [B, S, G, Ro]
        return self.wo_b(o.flatten(2))  # [B, S, G, Ro] -> [B, S, G·Ro] -> wo_b -> [B, S, D]

    def forward(self, x, shared: Shared):  # x: [B, S, D]
        c = self.cfg
        B, S, _ = x.shape
        H, hd, r = c.n_heads, c.head_dim, c.rope_head_dim
        freqs = self.freqs(S)  # [S, r/2]

        qr = self.q_norm(self.wq_a(x))  # [B, S, D] -> wq_a -> [B, S, Rq] -> q_norm -> [B, S, Rq]
        # qr [B, S, Rq] -> wq_b -> [B, S, H·hd] -> [B, S, H, hd]，每个头后 r 维加 RoPE
        q = rope_tail(self.wq_b(qr).unflatten(-1, (H, hd)), freqs, r)
        kv = rope_tail(self.kv_norm(self.wkv(x)), freqs, r)  # [B, S, D] -> wkv -> [B, S, hd]：滑窗 KV
        idxs = window_idxs(S, c.window_size).expand(B, -1, -1)  # [S, min(S, W)] -> [B, S, min(S, W)]

        if self.ratio:
            # Full 层：x [B, S, D] -> latent [B, n, hd]（RoPE 之前）；其余层为 None
            latent = self.compressor(x) if self.is_kv_source else None
            if self.is_index_source:  # indexer 要用未加 RoPE 的 latent，所以先跑
                shared.topk_idxs = self.indexer(x, qr, latent, freqs, self.ratio, shared)  # [B, S, min(K, n)]
            if latent is not None:  # 第 j 个 latent 的位置是 j·ratio：[B, n, hd] -> [B, n, hd]
                shared.compress_kv = rope_tail(latent, freqs[:: self.ratio][: latent.size(1)], r)
            cidx = shared.topk_idxs  # [B, S, ≤K]：Reuse 层用前面层选好的
            kv = torch.cat([kv, shared.compress_kv], dim=1)  # [B, S, hd] ‖ [B, n, hd] -> [B, S + n, hd]
            # 压缩位置排在滑窗之后（下标 + S）：[B, S, min(S, W)] ‖ [B, S, ≤K] -> [B, S, T]
            idxs = torch.cat([idxs, torch.where(cidx >= 0, cidx + S, -1)], dim=-1)

        o = sparse_attn(q, kv, self.attn_sink, idxs, hd**-0.5)  # q [B, S, H, hd]，kv [B, S + n, hd] -> [B, S, H, hd]
        o = rope_tail(o, freqs, r, inverse=True)  # [B, S, H, hd]：V 也带 RoPE，输出转回去
        return self.output(o)  # [B, S, H, hd] -> [B, S, D]


# ---------------------------------------------------------------- MoE


class Gate(nn.Module):
    """路由。x: [N, D] -> weights: [N, k]，indices: [N, k]

    score = sqrt(softplus(x · Wᵀ))：[N, E]。按 score + bias 选 top-k；bias 只影响选谁，不进权重；
    图像 token 用 bias_vl。权重 = 选中的 score 归一化后乘 route_scale (1.5)。
    """

    def __init__(self, cfg: Config, n_experts: int, topk: int):
        super().__init__()
        self.topk, self.route_scale = topk, cfg.route_scale
        self.weight = nn.Parameter(torch.randn(n_experts, cfg.dim) * cfg.dim**-0.5)  # [E, D]，BF16
        self.bias = nn.Parameter(torch.zeros(n_experts))  # [E]，FP32
        self.bias_vl = nn.Parameter(torch.zeros(n_experts))  # [E]，FP32

    def forward(self, x, image_mask=None):  # x: [N, D]，image_mask: [N]
        scores = F.softplus(F.linear(x.float(), self.weight.float())).sqrt()  # [N, D] · [E, D]ᵀ -> [N, E]
        # bias [E]；有图像时按 image_mask [N] 逐 token 选 bias_vl -> [N, E]
        bias = self.bias if image_mask is None else torch.where(image_mask[:, None], self.bias_vl, self.bias)
        indices = (scores + bias).topk(self.topk, dim=-1).indices  # [N, E] -> [N, k]
        weights = scores.gather(1, indices)  # 不带 bias 的分数 [N, k]
        return weights / (weights.sum(-1, keepdim=True) + 1e-20) * self.route_scale, indices  # [N, k]、[N, k]


class Expert(nn.Module):
    """SwiGLU。x: [N, D] -> [N, D]。routed expert 原实现是 FP4，shared expert 是 FP8。"""

    def __init__(self, dim: int, inter_dim: int, limit: float):
        super().__init__()
        self.w1 = nn.Linear(dim, inter_dim, bias=False)  # gate [I, D]
        self.w3 = nn.Linear(dim, inter_dim, bias=False)  # up   [I, D]
        self.w2 = nn.Linear(inter_dim, dim, bias=False)  # down [D, I]
        self.limit = limit

    def forward(self, x, weights=None):  # x: [N, D]，weights: [N, 1]
        gate = self.w1(x).float().clamp(max=self.limit)  # [N, D] -> [N, I]，gate 只截上限
        up = self.w3(x).float().clamp(-self.limit, self.limit)  # [N, D] -> [N, I]，up 上下都截
        h = F.silu(gate) * up  # [N, I]
        if weights is not None:
            h = weights * h  # [N, 1] × [N, I] -> [N, I]：路由权重在 w2 之前乘
        return self.w2(h.to(x.dtype))  # [N, I] -> [N, D]


class MoE(nn.Module):
    """x: [B, S, D] -> [B, S, D]：y = Σ_{选中的 k 个} w_e · expert_e(x) + shared_expert(x)。40 层都是 MoE。"""

    def __init__(self, cfg: Config, layer_id: int):
        super().__init__()
        backbone = layer_id < cfg.n_layers
        E = cfg.n_routed_experts if backbone else cfg.dspark_n_routed_experts  # 384，DSpark 层 128
        k = cfg.n_activated_experts if backbone else cfg.dspark_n_activated_experts  # 6，DSpark 层 3
        self.gate = Gate(cfg, E, k)
        self.experts = nn.ModuleList(Expert(cfg.dim, cfg.moe_inter_dim, cfg.swiglu_limit) for _ in range(E))
        self.shared_experts = Expert(cfg.dim, cfg.moe_inter_dim, cfg.swiglu_limit)

    def forward(self, x, image_mask=None):  # x: [B, S, D]
        shape = x.shape
        x = x.reshape(-1, shape[-1])  # [B, S, D] -> [N, D]
        weights, indices = self.gate(x, None if image_mask is None else image_mask.flatten())  # [N, k]、[N, k]
        y = torch.zeros_like(x, dtype=torch.float32)  # [N, D]
        for e in indices.unique().tolist():
            tok, slot = torch.where(indices == e)  # 选了 expert e 的 n_e 个 token：[n_e]、[n_e]
            y[tok] += self.experts[e](x[tok], weights[tok, slot, None])  # [n_e, D]、[n_e, 1] -> [n_e, D]
        y += self.shared_experts(x)  # [N, D] -> [N, D]
        return y.type_as(x).view(shape)  # [N, D] -> [B, S, D]


# ---------------------------------------------------------------- Engram


def engram_layout(cfg: Config):
    """每个 engram 层、每个 (n-gram 长度, 头) 一个互不相同的质数作哈希桶数 -> 每层 [max_n-1, n_heads]。

    表的行数 = 这些质数之和（V4.1-Flash：L1 384006168 行，L14 384016682 行，各 256 维 FP8）。
    """

    def next_prime(n, seen):
        n += 1
        while n in seen or any(n % d == 0 for d in range(2, math.isqrt(n) + 1)):
            n += 1
        return n

    seen, layout = set(), []
    for _ in cfg.engram_layer_ids:
        rows = []
        for _ in range(cfg.engram_max_ngram_size - 1):
            p, row = cfg.engram_vocab_size - 1, []
            for _ in range(cfg.engram_n_heads):
                p = next_prime(p, seen)
                seen.add(p)
                row.append(p)
            rows.append(row)
        layout.append(torch.tensor(rows))
    return layout


def engram_multipliers(cfg: Config, layer_id: int):
    """每层 max_n 个奇数乘子（engram.py 的 compute_hash_multipliers）。"""
    bound = max(1, (np.iinfo(np.int64).max // cfg.engram_compressed_vocab_size) // 2)
    rng = np.random.default_rng(10007 * layer_id)
    v = rng.integers(0, bound, size=(cfg.engram_max_ngram_size,), dtype=np.int64)
    return torch.tensor(v * 2 + 1)


def ngram_hash_ids(tokens, multipliers, primes, pad_id):
    """以每个位置结尾的 2…max_n-gram 的哈希行号（engram.py 的 NgramHashState，不含 cache）。

    tokens: [B, S]，原实现先用 tokenizer 归一化映射（大小写、空格等合并，129280 -> 99092 个 id），
    图像位置不参与 n-gram。multipliers: [max_n]，primes: [max_n-1, n_heads]
    -> [B, S, (max_n-1)·n_heads]（V4.1-Flash 是 3 × 8 = 24 个行号）
    """
    S, max_n = tokens.size(1), multipliers.numel()
    # 右移 i 位（前面补 pad）的 tokens 叠成 [B, S, max_n]：第 i 列是往前第 i 个位置的 token
    hist = torch.stack([F.pad(tokens, (i, 0), value=pad_id)[:, :S] for i in range(max_n)], dim=-1)
    products = hist * multipliers  # [B, S, max_n] × [max_n] -> [B, S, max_n]
    rolling, ids = products[..., 0], []  # rolling: [B, S]
    for i in range(1, max_n):
        rolling = rolling ^ products[..., i]  # [B, S]：(i+1)-gram 的哈希
        ids.append(rolling.unsqueeze(-1) % primes[i - 1])  # [B, S, 1] % [n_heads] -> [B, S, n_heads]
    flat = primes.flatten()  # [(max_n-1)·n_heads]
    # max_n-1 个 [B, S, n_heads] 拼成 [B, S, (max_n-1)·n_heads]，再加每个 (n, 头) 在表里的起始行
    return torch.cat(ids, dim=-1) + (torch.cumsum(flat, 0) - flat)


class Engram(nn.Module):
    """n-gram 查表记忆。在 L1、L14 的 Block 之前，作用在 C 份残差流上。

    hash_ids: [B, S, 24] -> embed -> [B, S, 24, 256] -> 拼成 6144 -> wkv -> [B, S, (C+1)·D]
      = C 个 key（每份残差流一个）+ 1 个共用的 value
    x: [B, S, C, D] -> x + gate · value，gate: [B, S, C] = sigmoid(带符号开方(归一化的 <x, key>))
    """

    def __init__(self, cfg: Config, layer_id: int, primes):
        super().__init__()
        self.C, self.D, self.eps = cfg.hc_mult, cfg.dim, cfg.norm_eps
        self.register_buffer("primes", primes, persistent=False)
        self.register_buffer("multipliers", engram_multipliers(cfg, layer_id), persistent=False)
        n_cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads
        self.embed = nn.Embedding(int(primes.sum()), cfg.engram_head_dim)  # [rows, 256]，FP8
        self.wkv = nn.Linear(n_cols * cfg.engram_head_dim, cfg.dim * (cfg.hc_mult + 1), bias=False)  # [25600, 6144]
        self.q_weight = nn.Parameter(torch.ones(cfg.hc_mult, cfg.dim))  # [C, D]
        self.k_weight = nn.Parameter(torch.ones(cfg.hc_mult, cfg.dim))  # [C, D]

    def forward(self, x, hash_ids):  # x: [B, S, C, D]，hash_ids: [B, S, 24]
        # embed: [B, S, 24] -> [B, S, 24, 256] -> 拼成 [B, S, 6144] -> wkv -> [B, S, (C+1)·D]
        kv = self.wkv(self.embed(hash_ids).flatten(-2))
        key, value = kv.split([self.C * self.D, self.D], dim=-1)  # [B, S, C·D]、[B, S, D]
        key = key.float().unflatten(-1, (self.C, self.D))  # [B, S, C·D] -> [B, S, C, D]
        h = x.float()  # [B, S, C, D]
        # 每份残差流、每个 key 各自的 1/RMS 相乘：[B, S, C]
        rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (h * self.q_weight * self.k_weight * key).sum(-1) * rstd * self.D**-0.5  # [B, S, C, D] -> [B, S, C]
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))  # [B, S, C]
        # value [B, S, D] -> [B, S, 1, D]，乘 gate [B, S, C, 1] 后加到每份上 -> [B, S, C, D]
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


# ---------------------------------------------------------------- Block（mHC）


def hc_split_sinkhorn(mixes, scale, base, C, iters, eps):
    """mixes: [B, S, (2+C)·C] -> pre: [B, S, C]，post: [B, S, C]，comb: [B, S, C, C]（近似双随机）"""
    pre = torch.sigmoid(mixes[..., :C] * scale[0] + base[:C]) + eps  # [B, S, C]
    post = 2 * torch.sigmoid(mixes[..., C : 2 * C] * scale[1] + base[C : 2 * C])  # [B, S, C]
    comb = (mixes[..., 2 * C :] * scale[2] + base[2 * C :]).unflatten(-1, (C, C))  # [B, S, C·C] -> [B, S, C, C]
    comb = comb.softmax(-1) + eps  # 每行 softmax，[B, S, C, C]
    comb = comb / (comb.sum(-2, keepdim=True) + eps)  # 每列归一，[B, S, C, C]
    for _ in range(iters - 1):  # Sinkhorn：行、列交替归一，形状不变
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


class Block(nn.Module):
    """一层。残差流是 C = 4 份拷贝 x: [B, S, C, D]。attention 和 MoE 两个子层都这样接：

      1. 由残差流算出 pre / post / comb：hc_fn [(2+C)·C, C·D] = [24, 20480]
      2. 用 pre 把 C 份加权合成一份 -> norm -> 子层 -> [B, S, D]
      3. 新残差流第 c 份 = post[c] · 子层输出 + Σ_j comb[j, c] · 旧残差流第 j 份
    Single-Pass：一次投影算出的 pre 留给下一个子层用。attention 用上一层 MoE 前算的 pre，
    MoE 用本层 attention 前算的 pre。
    """

    attn_cls = Attention

    def __init__(self, cfg: Config, layer_id: int, engram_primes=None):
        super().__init__()
        C, D = cfg.hc_mult, cfg.dim
        self.C, self.eps, self.hc_eps, self.iters = C, cfg.norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters
        self.attn = self.attn_cls(cfg, layer_id)
        self.ffn = MoE(cfg, layer_id)
        self.attn_norm = RMSNorm(D, cfg.norm_eps)
        self.ffn_norm = RMSNorm(D, cfg.norm_eps)
        self.engram = Engram(cfg, layer_id, engram_primes) if engram_primes is not None else None
        mix = (2 + C) * C
        self.hc_attn_fn = nn.Parameter(torch.randn(mix, C * D) * 0.02)  # [24, 20480]，FP32
        self.hc_ffn_fn = nn.Parameter(torch.randn(mix, C * D) * 0.02)
        self.hc_attn_base = nn.Parameter(torch.zeros(mix))
        self.hc_ffn_base = nn.Parameter(torch.zeros(mix))
        self.hc_attn_scale = nn.Parameter(torch.ones(3))
        self.hc_ffn_scale = nn.Parameter(torch.ones(3))

    def hc_mixes(self, x, fn, scale, base):  # x: [B, S, C, D]，fn: [(2+C)·C, C·D]
        x = x.flatten(2).float()  # [B, S, C, D] -> [B, S, C·D]
        # [B, S, C·D] · fnᵀ -> [B, S, (2+C)·C]，再乘每个 token 的 1/RMS [B, S, 1]
        mixes = F.linear(x, fn) * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return hc_split_sinkhorn(mixes, scale, base, self.C, self.iters, self.hc_eps)  # pre、post、comb

    @staticmethod
    def hc_pre(x, pre):  # [B, S, C, D]、[B, S, C] -> [B, S, D]
        return (pre.unsqueeze(-1) * x.float()).sum(dim=2).to(x.dtype)  # [B, S, C, 1] × [B, S, C, D]，对 C 求和

    @staticmethod
    def hc_post(y, residual, post, comb):  # y: [B, S, D]，residual: [B, S, C, D] -> [B, S, C, D]
        # comb [B, S, C, C, 1] × residual [B, S, C, 1, D]，对 j（dim 2）求和 -> [B, S, C, D]
        mixed = (comb.unsqueeze(-1) * residual.unsqueeze(-2)).sum(dim=2)
        # post [B, S, C, 1] × y [B, S, 1, D] -> [B, S, C, D]，再加 mixed
        return (post.unsqueeze(-1) * y.unsqueeze(-2) + mixed).type_as(y)

    def forward(self, x, pre_mix, image_mask=None, **attn_kwargs):
        """x: [B, S, C, D]，pre_mix: [B, S, C] -> (x: [B, S, C, D]，给下一层的 pre_mix)"""
        residual = x  # [B, S, C, D]
        # attn_pre、attn_post: [B, S, C]，attn_comb: [B, S, C, C]
        attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        # [B, S, C, D] -> hc_pre -> [B, S, D] -> attn_norm -> attn -> [B, S, D]
        h = self.attn(self.attn_norm(self.hc_pre(x, pre_mix)), **attn_kwargs)
        x = self.hc_post(h, residual, attn_post, attn_comb)  # [B, S, D]、[B, S, C, D] -> [B, S, C, D]

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        # [B, S, C, D] -> hc_pre -> [B, S, D] -> ffn_norm -> MoE -> [B, S, D]
        h = self.ffn(self.ffn_norm(self.hc_pre(x, attn_pre)), image_mask)
        x = self.hc_post(h, residual, ffn_post, ffn_comb)  # -> [B, S, C, D]
        return x, ffn_pre  # [B, S, C, D]；给下一层的 pre_mix [B, S, C]


def identity_pre_mix(B, S, C):  # -> [B, S, C]
    pre = torch.zeros(B, S, C)
    pre[..., 0] = 1.0  # 第一层合成时只取第 0 份（4 份此时完全相同）
    return pre


# ---------------------------------------------------------------- DSpark（投机解码草稿）


class DSparkAttention(Attention):
    """草稿块的 attention，只有滑窗。

    x: [B, L, D]（草稿块，位置 p+1 … p+L），main_x: [B, P, D]（主模型最近 P ≤ W 个位置，… p）
    KV = 本层 wkv 由 main_x 算出的 P 个 + 块内 L 个；块内每个 query 看全部 P + L 个（块内互相可见）。
    """

    def forward(self, x, main_x, pos):  # x: [B, L, D]，main_x: [B, P, D]
        c = self.cfg
        B, L, _ = x.shape
        P = main_x.size(1)
        H, hd, r = c.n_heads, c.head_dim, c.rope_head_dim
        freqs = self.freqs(pos + L + 1)  # [pos + L + 1, r/2]
        main_f, blk_f = freqs[pos - P + 1 : pos + 1], freqs[pos + 1 : pos + 1 + L]  # [P, r/2]、[L, r/2]
        main_kv = rope_tail(self.kv_norm(self.wkv(main_x)), main_f, r)  # [B, P, D] -> wkv -> [B, P, hd]
        # x [B, L, D] -> wq_a -> [B, L, Rq] -> q_norm -> wq_b -> [B, L, H·hd] -> [B, L, H, hd]
        q = rope_tail(self.wq_b(self.q_norm(self.wq_a(x))).unflatten(-1, (H, hd)), blk_f, r)
        # main_kv [B, P, hd] ‖ 块内 kv [B, L, hd] -> [B, P + L, hd]
        kv = torch.cat([main_kv, rope_tail(self.kv_norm(self.wkv(x)), blk_f, r)], dim=1)
        idxs = torch.arange(P + L).expand(B, L, -1)  # [B, L, P + L]：全部可见
        # sparse_attn -> [B, L, H, hd] -> 去掉 RoPE -> [B, L, H, hd]
        o = rope_tail(sparse_attn(q, kv, self.attn_sink, idxs, hd**-0.5), blk_f, r, inverse=True)
        return self.output(o)  # [B, L, H, hd] -> [B, L, D]


class MarkovHead(nn.Module):
    """前一个 token -> 256 维 embed -> 词表上的偏置（低秩的 bigram）。"""

    def __init__(self, cfg: Config):
        super().__init__()
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dspark_markov_rank)  # [V, 256]
        self.head = nn.Linear(cfg.dspark_markov_rank, cfg.vocab_size, bias=False)  # [V, 256]

    def forward(self, token):  # [B] -> logits 偏置 [B, V]，embed [B, 256]
        e = self.embed(token)  # [B] -> [B, 256]
        return self.head(e).float(), e  # [B, 256] -> [B, V]；[B, 256]


class DSparkBlock(Block):
    """checkpoint 里的 mtp.0–2：普通 Block，但 attention 只有滑窗、MoE 是 128 选 3。"""

    attn_cls = DSparkAttention

    def __init__(self, cfg: Config, layer_id: int):
        super().__init__(cfg, layer_id)
        stage = layer_id - cfg.n_layers
        if stage == 0:  # mtp.0：把主模型 L37–39 的输入投影成 main_x
            n_target = len(cfg.dspark_target_layer_ids)
            self.main_proj = nn.Linear(cfg.dim * n_target, cfg.dim, bias=False)  # [D, 3D]，FP8
            self.main_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        if stage == cfg.n_mtp_layers - 1:  # mtp.2：输出端
            self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
            self.markov_head = MarkovHead(cfg)
            self.confidence_head = nn.Linear(cfg.dim + cfg.dspark_markov_rank, 1, bias=False)  # [1, D + 256]


# ---------------------------------------------------------------- 视觉


def vision_cos_sin(n_h, n_w, dim, theta):
    """2D RoPE：每个 patch 的行号、列号各占 dim/2 个频率 -> cos、sin: [n, 1, dim]"""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))  # [dim/2]
    pos = torch.stack(torch.meshgrid(torch.arange(n_h), torch.arange(n_w), indexing="ij"), dim=-1)  # [n_h, n_w, 2]
    # [n, 2, 1] × [dim/2] -> [n, 2, dim/2] -> [n, dim]：前一半按行号，后一半按列号
    freqs = (pos.reshape(-1, 2, 1).float() * inv_freq).flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)  # [n, 1, dim]、[n, 1, dim]


def rotate_half(x, cos, sin):  # x: [n, h, 2·dim]，cos / sin: [n, 1, dim] -> [n, h, 2·dim]
    x1, x2 = x.float().chunk(2, dim=-1)  # 各 [n, h, dim]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


class VisionBlock(nn.Module):
    """pre-norm Transformer 层：整张图内双向注意力（16 头 × 64 维）+ SwiGLU MLP。x: [n, 1024] -> [n, 1024]"""

    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.vision_dim
        self.n_heads = cfg.vision_n_heads
        self.norm1, self.norm2 = RMSNorm(d, 1e-6), RMSNorm(d, 1e-6)
        self.wqkv = nn.Linear(d, 3 * d)  # [3d, d] + bias
        self.wo = nn.Linear(d, d)  # [d, d] + bias
        self.w1 = nn.Linear(d, 2 * cfg.vision_inter_dim, bias=False)  # gate ‖ up：[2·Iv, d]，Iv = 2816
        self.w2 = nn.Linear(cfg.vision_inter_dim, d, bias=False)  # [d, Iv]

    def forward(self, x, cos, sin):  # x: [n, d]，d = 1024
        n = x.size(0)
        # [n, d] -> norm1 -> wqkv -> [n, 3d] -> 3 份 [n, d] -> 各 [n, 16, 64]
        q, k, v = (t.view(n, self.n_heads, -1) for t in self.wqkv(self.norm1(x)).chunk(3, dim=-1))
        q, k = rotate_half(q, cos, sin), rotate_half(k, cos, sin)  # [n, 16, 64]
        # 转成 [16, n, 64] 做整图双向注意力 -> [16, n, 64]
        o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
        x = x + self.wo(o.transpose(0, 1).reshape(n, -1))  # [16, n, 64] -> [n, 16, 64] -> [n, d] -> wo -> [n, d]
        gate, up = self.w1(self.norm2(x)).chunk(2, dim=-1)  # [n, d] -> [n, 2·Iv] -> 各 [n, Iv]
        return x + self.w2(F.silu(gate) * up)  # [n, Iv] -> w2 -> [n, d]


class ViT(nn.Module):
    """一张图：patches [n_h·n_w, 3·14·14] -> [n_h·n_w, 1024]，32 层 VisionBlock。"""

    def __init__(self, cfg: Config):
        super().__init__()
        self.patch_embed = nn.Linear(3 * cfg.vision_patch_size**2, cfg.vision_dim)  # [1024, 588] + bias
        self.blocks = nn.ModuleList(VisionBlock(cfg) for _ in range(cfg.vision_n_layers))
        self.norm = RMSNorm(cfg.vision_dim, 1e-6)
        self.rope_dim, self.theta = cfg.vision_dim // cfg.vision_n_heads // 2, cfg.vision_rope_theta  # 32

    def forward(self, patches, n_h, n_w):  # patches: [n, 3·14·14]，n = n_h·n_w
        x = self.patch_embed(patches)  # [n, 588] -> [n, 1024]
        cos, sin = vision_cos_sin(n_h, n_w, self.rope_dim, self.theta)  # [n, 1, 32]、[n, 1, 32]
        for blk in self.blocks:
            x = blk(x, cos, sin)  # [n, 1024] -> [n, 1024]
        return self.norm(x)  # [n, 1024]


class Aligner(nn.Module):
    """[n_h·n_w, 1024] -> 3×3 相邻 patch 拼成一个 [⌈n_h/3⌉·⌈n_w/3⌉, 9216] -> w1 -> GELU -> w2 -> [.., D]"""

    def __init__(self, cfg: Config):
        super().__init__()
        self.r = cfg.vision_downsample_ratio
        self.w1 = nn.Linear(cfg.vision_dim * self.r**2, cfg.dim)  # [D, 9216] + bias
        self.w2 = nn.Linear(cfg.dim, cfg.dim)  # [D, D] + bias

    def forward(self, x, n_h, n_w):  # x: [n_h·n_w, 1024]
        r = self.r
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)  # [n_h·n_w, 1024] -> [n_h, n_w, 1024] -> [1024, n_h, n_w]
        x = F.pad(x, (0, -n_w % r, 0, -n_h % r))  # 补到 3 的倍数：[1024, h3, w3]
        # 每个 3×3 块拼成一列：[1, 1024, h3, w3] -> [1, 9216, m] -> [m, 9216]，m = h3·w3/9
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
        return self.w2(F.gelu(self.w1(x)))  # [m, 9216] -> w1 -> [m, D] -> GELU -> w2 -> [m, D]


# ---------------------------------------------------------------- 整个模型


class Transformer(nn.Module):
    """input_ids: [B, S] -> logits: [B, V]（最后一个位置），main_hidden: [B, S, 3D]（给 DSpark）

    embed -> 复制成 C 份 -> 40 层 Block（L1、L14 先加 Engram）-> 合成一份 -> norm -> head
    CED：L0–19 是 encoder，L20–39 是 decoder。decoder 的长程 KV 只来自 L20 的 compressor
    （ratio 1，对 encoder 输出逐 token 投影），decoder 各层自己只有 W 个 token 的滑窗 KV。
    所以 prefill 时推理引擎只让最后 W 个 token 过 L20–39，它们的 decoder 滑窗也不往前读
    （SWA Bounded Replay，与完整 prefill 数值上不完全相同；依赖关系见 README 2.3 节的图）；这里按完整 prefill 全部都算。
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        primes = dict(zip(cfg.engram_layer_ids, engram_layout(cfg), strict=True))
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)  # [V, D]，BF16
        self.layers = nn.ModuleList(Block(cfg, i, primes.get(i)) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)  # [V, D]，BF16（与 embed 不共享）
        self.mtp = nn.ModuleList(DSparkBlock(cfg, cfg.n_layers + i) for i in range(cfg.n_mtp_layers))
        self.vision, self.aligner = ViT(cfg), Aligner(cfg)

    def encode_image(self, patches, n_h, n_w):
        """一张图 -> [⌈n_h/3⌉·⌈n_w/3⌉, D]，按行优先填进输入序列里的图像位置。"""
        return self.aligner(self.vision(patches, n_h, n_w), n_h, n_w)  # [n, 588] -> ViT -> [n, 1024] -> [m, D]

    def forward(self, input_ids, image_embeds=None, image_mask=None):  # input_ids: [B, S]
        cfg = self.cfg
        B, S = input_ids.shape
        h = self.embed(input_ids)  # [B, S] -> [B, S, D]
        if image_embeds is not None:  # 图像位置换成 ViT + aligner 的输出（起止、换行符用可学习的 embedding）
            # image_embeds [m, D] 按 image_mask [B, S] 依次填进图像位置，h 仍是 [B, S, D]
            h = h.masked_scatter(image_mask.unsqueeze(-1), image_embeds)
        x = h.unsqueeze(2).repeat(1, 1, cfg.hc_mult, 1)  # [B, S, D] -> [B, S, 1, D] -> [B, S, C, D]
        pre_mix = identity_pre_mix(B, S, cfg.hc_mult)  # [B, S, C]
        shared, main_hiddens = Shared(), []
        for i, layer in enumerate(self.layers):
            if layer.engram is not None:
                e = layer.engram
                # hash_ids: [B, S] -> [B, S, 24]；x: [B, S, C, D] -> [B, S, C, D]
                x = e(x, ngram_hash_ids(input_ids, e.multipliers, e.primes, cfg.engram_pad_id))
            if i in cfg.dspark_target_layer_ids:
                main_hiddens.append(x.mean(dim=2))  # [B, S, C, D] -> 4 份取平均 [B, S, D]，DSpark 读这几层的输入
            # x [B, S, C, D] -> [B, S, C, D]；pre_mix [B, S, C] -> 下一层用的 [B, S, C]
            x, pre_mix = layer(x, pre_mix, image_mask, shared=shared)
        h = Block.hc_pre(x, pre_mix)  # [B, S, C, D] -> [B, S, D]
        logits = self.head(self.norm(h)[:, -1]).float()  # [B, S, D] -> 只取最后一个位置 [B, D] -> head -> [B, V]
        return logits, torch.cat(main_hiddens, dim=-1)  # [B, V]；3 个 [B, S, D] -> [B, S, 3D]

    def draft(self, main_hidden, token, pos):
        """DSpark 一步：一次草拟 L = 5 个 token（半自回归）。

        main_hidden: [B, P, 3D]（主模型最近 P ≤ W 个位置），token: [B]（主模型刚采样出的位置 p+1 的 token）
        -> drafts: [B, L]（位置 p+2 … p+L+1），confidence: [B, L]
        """
        cfg, first, last = self.cfg, self.mtp[0], self.mtp[-1]
        L = cfg.dspark_block_size
        main_x = first.main_norm(first.main_proj(main_hidden))  # [B, P, 3D] -> main_proj -> [B, P, D] -> norm
        ids = torch.full((token.size(0), L), cfg.dspark_noise_token_id)  # [B, L]
        ids[:, 0] = token  # 块的输入：[token, noise, noise, noise, noise]
        x = self.embed(ids).unsqueeze(2).repeat(1, 1, cfg.hc_mult, 1)  # [B, L] -> [B, L, D] -> [B, L, C, D]
        pre_mix = identity_pre_mix(token.size(0), L, cfg.hc_mult)  # [B, L, C]
        for blk in self.mtp:
            x, pre_mix = blk(x, pre_mix, main_x=main_x, pos=pos)  # [B, L, C, D] -> [B, L, C, D]
        h = Block.hc_pre(x, pre_mix)  # [B, L, C, D] -> [B, L, D]
        logits = self.head(last.norm(h)).float()  # [B, L, D] -> [B, L, V]：L 个位置的隐状态一次算出
        out, embeds = [token], []
        for i in range(L):  # 再逐个加上前一个草稿 token 的 Markov 偏置、采样（这里用 argmax）
            bias, e = last.markov_head(out[-1])  # [B] -> [B, V]、[B, 256]
            out.append((logits[:, i] + bias).argmax(-1))  # [B, V] -> [B]
            embeds.append(e)
        # h [B, L, D] ‖ Markov embed [B, L, 256] -> [B, L, D + 256] -> proj -> [B, L, 1] -> [B, L]
        confidence = last.confidence_head(torch.cat([h, torch.stack(embeds, 1)], dim=-1).float()).squeeze(-1)
        return torch.stack(out[1:], dim=1), confidence  # [B, L]、[B, L]


# ---------------------------------------------------------------- 自检


def kv_cache_bytes_per_token(cfg: Config) -> float:
    """全局 KV cache（每个 Full 层的压缩 KV + index K）每 token 字节数。滑窗 KV 有上限，不计。"""
    latent = cfg.head_dim / 2 + cfg.head_dim / 16  # FP4 E2M1 + 每 16 个一个 E4M3 scale
    index_k = cfg.index_head_dim / 2 + cfg.index_head_dim / 32  # FP4 + 每 32 个一个 E8M0 scale
    return sum((latent + index_k) / cfg.compress_ratios[i] for i in cfg.kv_source_layers)


def tiny_config() -> Config:
    """同样的结构，缩小每个维度：8 层（L0–3 encoder，L4–7 decoder）+ 1 个 DSpark 层。"""
    return Config(
        vocab_size=1000, dim=64, n_layers=8, n_heads=4, head_dim=32, rope_head_dim=8, q_lora_rank=32,
        o_groups=2, o_lora_rank=16, window_size=8, compress_ratios=(0, 0, 2, 2, 1, 1, 1, 1, 0),
        kv_source_layers=(2, 4), index_source_layers=(2, 4, 6), candidate_source_layer=4,
        candidate_topk_blocks=3, candidate_block_size=4, index_n_heads=4, index_head_dim=16, index_topk=6,
        original_seq_len=64, n_routed_experts=8, n_activated_experts=2, moe_inter_dim=32,
        engram_layer_ids=(1, 3), engram_num_embeddings=(), engram_n_heads=2, engram_head_dim=8,
        engram_vocab_size=50, engram_compressed_vocab_size=1000, n_mtp_layers=1, dspark_block_size=3,
        dspark_noise_token_id=999, dspark_target_layer_ids=(5, 6, 7), dspark_markov_rank=16,
        dspark_n_routed_experts=4, dspark_n_activated_experts=2, vision_n_layers=1, vision_dim=32,
        vision_n_heads=2, vision_inter_dim=48, vision_patch_size=4,
    )  # fmt: skip


if __name__ == "__main__":
    real = Config()
    modes = [layer_mode(real, i) for i in range(real.n_layers + real.n_mtp_layers)]
    for start in range(0, len(modes), 10):
        print("  ".join(f"L{i}:{modes[i]}" for i in range(start, min(start + 10, len(modes)))))
    print("全局 KV cache 每 token 字节:", kv_cache_bytes_per_token(real))
    rows = [int(p.sum()) for p in engram_layout(real)]
    print("Engram 表行数:", rows, "config:", list(real.engram_num_embeddings))

    torch.manual_seed(0)
    cfg = tiny_config()
    model = Transformer(cfg).eval()
    B, S = 2, 40
    ids = torch.randint(3, 900, (B, S))
    with torch.no_grad():
        # 一张 6×6 patch 的图 -> 2×2 = 4 个图像 token，放在每个序列的第 5–8 个位置
        n_h = n_w = 6
        img = model.encode_image(torch.randn(n_h * n_w, 3 * cfg.vision_patch_size**2), n_h, n_w)
        mask = torch.zeros(B, S, dtype=torch.bool)
        mask[:, 5:9] = True
        logits, main_hidden = model(ids, img.repeat(B, 1), mask)
        print("image tokens", tuple(img.shape), "logits", tuple(logits.shape), "main_hidden", tuple(main_hidden.shape))
        drafts, conf = model.draft(main_hidden[:, -cfg.window_size :], logits.argmax(-1), pos=S - 1)
        print("drafts", tuple(drafts.shape), "confidence", tuple(conf.shape))

        # sparse_attn + 滑窗下标 == 带滑窗 mask 的普通注意力
        q, kv, sink = torch.randn(1, 12, 2, 8), torch.randn(1, 12, 8), torch.zeros(2)
        o = sparse_attn(q, kv, sink, window_idxs(12, 4).unsqueeze(0), 8**-0.5)
        i, j = torch.arange(12).unsqueeze(1), torch.arange(12)
        logit = torch.einsum("bshd,btd->bsht", q, kv) * 8**-0.5
        logit = logit.masked_fill(((j > i) | (j <= i - 4)).view(1, 12, 1, 12), float("-inf"))
        p = torch.cat([logit, sink.view(1, 1, 2, 1).expand(1, 12, 2, 1)], -1).softmax(-1)[..., :-1]
        assert torch.allclose(o, torch.einsum("bsht,btd->bshd", p, kv), atol=1e-5)
    print("ok")
