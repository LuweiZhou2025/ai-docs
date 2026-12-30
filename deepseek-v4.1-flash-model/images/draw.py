#!/usr/bin/env python3
"""Draws the figures used by the .md files one level up.

Usage: python draw.py <dir with NotoSansSC-{Regular,Medium,Bold}.otf from notofonts/noto-cjk Sans/SubsetOTF/SC>
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

for weight in ("Regular", "Medium", "Bold"):
    font_manager.fontManager.addfont(os.path.join(sys.argv[1], f"NotoSansSC-{weight}.otf"))
plt.rcParams["font.family"] = "Noto Sans SC"
OUT = os.path.dirname(os.path.abspath(__file__))

DARK, SUB = "#262626", "#595959"
MODE = {  # fill, text
    "SWA": ("#BFBFBF", DARK),
    "Full": ("#1F4E79", "white"),
    "Reuse": ("#9DC3E6", DARK),
    "Reindex": ("#ED7D31", "white"),
}
ENGRAM, DSPARK = "#FFD966", "#E2D3F0"
BX, BW = 23.0, 135.0  # x range of the content column


def slide(height):
    fig = plt.figure(figsize=(16, height / 10))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fc, ec="none", lw=1.2, r=0.8, z=2, ls="-"):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, ls=ls)
    )


def text(ax, x, y, s, size=12, color=DARK, ha="center", va="center", z=6, weight="normal", bg=None, rotation=0):
    bbox = {"fc": bg, "ec": "none", "boxstyle": "round,pad=0.25"} if bg else None
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, zorder=z, linespacing=1.35, fontweight=weight,
            bbox=bbox, rotation=rotation)  # fmt: skip


def rect(ax, x, y, w, h, fc, ec="none", lw=0.0, hatch=None, z=2):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, hatch=hatch, zorder=z))


def arrow(ax, p, q, color=SUB, lw=1.4, rad=0.0, scale=12, z=4):
    ax.add_patch(
        FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=scale, lw=lw, color=color,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z)
    )  # fmt: skip


def title(ax, height, main, sub):
    text(ax, 2, height - 3.2, main, size=22, ha="left", weight="bold")
    text(ax, 2, height - 7.2, sub, size=12.5, color=SUB, ha="left")


def step(ax, y, h, head, sub):
    box(ax, 1.5, y, 19.5, h, fc="#F2F2F2", ec="#BFBFBF", lw=1.0)
    text(ax, 11.25, y + h - 2.6, head, size=14, weight="bold")
    text(ax, 11.25, y + (h - 4.2) / 2, sub, size=10.5, color=SUB)


def flow(ax, y, h, items, x0=BX, width=BW, gap=4.0, size=11.5):
    """Boxes left to right, joined by arrows."""
    w = (width - gap * (len(items) - 1)) / len(items)
    for i, (s, fc) in enumerate(items):
        x = x0 + i * (w + gap)
        box(ax, x, y, w, h, fc=fc, ec="#A6A6A6", lw=1.0)
        text(ax, x + w / 2, y + h / 2, s, size=size)
        if i:
            arrow(ax, (x - gap + 0.4, y + h / 2), (x - 0.4, y + h / 2), color=DARK, lw=1.6, scale=14)


def layer_mode(i):
    if i < 2:
        return "SWA"
    if i in (2, 8, 14, 20):
        return "Full"
    if i in (24, 28, 32, 36):
        return "Reindex"
    return "Reuse"


CELL = BW / 20


def layer_row(ax, y, first):
    for j in range(20):
        i = first + j
        fc, tc = MODE[layer_mode(i)]
        box(ax, BX + j * CELL + 0.25, y, CELL - 0.5, 6, fc=fc, r=0.6, z=3)
        text(ax, BX + (j + 0.5) * CELL, y + 3, f"L{i}", size=11, color=tc, weight="medium")


def bracket(ax, x0, x1, y, label, size=10.5, color=SUB):
    ax.plot([x0, x0, x1, x1], [y + 1.0, y, y, y + 1.0], color=color, lw=1.1, zorder=4)
    text(ax, (x0 + x1) / 2, y - 1.6, label, size=size, color=color)


def cell_x(i, first):
    return BX + (i - first + 0.5) * CELL


def overview():
    H = 110.0
    fig, ax = slide(H)
    title(ax, H, "DeepSeek-V4.1-Flash 总体结构",
          "40 层 MoE（L0–19 encoder + L20–39 decoder，全部是因果注意力），hidden 5120，残差流 4 份（mHC）；"
          "每 token 激活约 8B（prefill）/ 16B（decode）")  # fmt: skip

    # legend
    x = BX
    for name, label in (("SWA", "只有滑窗"), ("Full", "自己压缩 KV + 自己的 indexer"),
                        ("Reuse", "复用前面层的压缩 KV 和 top-K"),
                        ("Reindex", "复用压缩 KV，重新选 top-K")):  # fmt: skip
        box(ax, x, H - 12.4, 2.6, 2.0, fc=MODE[name][0], r=0.3, z=3)
        text(ax, x + 3.3, H - 11.4, f"{name}：{label}", size=11, color=SUB, ha="left")
        x += 34

    # ① input
    step(ax, 80, 15, "① 输入", "文字和图像\n在同一条序列里")
    box(ax, BX, 88.6, 44, 5, fc="#DEEBF7", ec="#A6A6A6", lw=1.0)
    text(ax, BX + 22, 91.1, "文字 token  [B, S]", size=12)
    box(ax, BX, 81.4, 44, 5, fc="#DEEBF7", ec="#A6A6A6", lw=1.0)
    text(ax, BX + 22, 83.9, "图像 → ViT 32 层 → aligner（3×3 patch 合成 1 个）", size=11)
    box(ax, 74, 81.4, 33, 12.2, fc="#BDD7EE", ec="#A6A6A6", lw=1.0)
    text(ax, 90.5, 87.5, "embed（图像位置换成图像特征）\n[B, S, 5120]", size=12)
    box(ax, 112, 81.4, 46, 12.2, fc="#9DC3E6", ec="#A6A6A6", lw=1.0)
    text(ax, 135, 87.5, "复制成 4 份：mHC 残差流\n[B, S, 4, 5120]", size=12, weight="medium")
    arrow(ax, (BX + 44.4, 91.1), (73.6, 89.0), color=DARK, lw=1.6, scale=14)
    arrow(ax, (BX + 44.4, 83.9), (73.6, 86.0), color=DARK, lw=1.6, scale=14)
    arrow(ax, (107.4, 87.5), (111.6, 87.5), color=DARK, lw=1.6, scale=14)

    # ② encoder
    step(ax, 55, 22, "② Encoder", "L0–19\n每 2 个 token\n压成 1 个 KV")
    layer_row(ax, 66.5, 0)
    for i in (1, 14):
        x = cell_x(i, 0)
        box(ax, x - 3.2, 73.4, 6.4, 2.8, fc=ENGRAM, ec="#BF9000", lw=0.8, r=0.5, z=3)
        text(ax, x, 74.8, "Engram", size=9.5)
        arrow(ax, (x, 73.3), (x, 72.6), color="#BF9000", lw=1.0, scale=8)
    bracket(ax, BX + 0.25, BX + 2 * CELL - 0.25, 64.8, "只有滑窗")
    for s in (2, 8, 14):
        bracket(ax, BX + s * CELL + 0.25, BX + (s + 6) * CELL - 0.25, 64.8, f"共用 L{s} 的压缩 KV")
    text(ax, BX + BW / 2, 59.6,
         "每层的注意力 = 自己最近 128 个 token 的滑窗 KV  +  本组压缩 KV 里由 indexer 选出的 512 个位置",
         size=11.5, color=DARK)  # fmt: skip

    # encoder output -> L20, routed around the right edge
    blue, xr, yc = "#1F4E79", 159.0, 53.6
    ax.plot([BX + BW, xr, xr, cell_x(20, 20)], [69.5, 69.5, yc, yc], color=blue, lw=2.0, zorder=4)
    arrow(ax, (cell_x(20, 20), yc), (cell_x(20, 20), 48.7), color=blue, lw=2.0, scale=16)
    text(ax, BX + BW / 2, yc + 1.8,
         "encoder 输出（即 L20 的输入）→ L20 的 compressor 逐 token 投影 → decoder 的全局 KV",
         size=11.5, color=blue, weight="medium")  # fmt: skip

    # ③ decoder
    step(ax, 28, 24, "③ Decoder", "L20–39\n长程 KV 只来自\nencoder 输出")
    layer_row(ax, 42.5, 20)
    bracket(ax, BX + 0.25, BX + BW - 0.25, 40.8,
            "20 层共用 L20 的全局 KV（每 token 一个 latent）；各层自己只有最近 128 个 token 的滑窗 KV")  # fmt: skip
    text(ax, BX + BW / 2, 34.8,
         "L20 先选 2048 个候选块（每块 8 个位置）；L24/28/32/36 只在这些候选里重新选 top-512，其余层直接复用",
         size=11, color=SUB)  # fmt: skip
    text(ax, BX + BW / 2, 31.0,
         "prefill：大多数 token 只过 L0–19（加上 L20 的 KV 投影），只有最后 128 个 token 过 L20–39；"
         "decode：每个 token 过全部 40 层",
         size=11, color="#C00000")  # fmt: skip

    # ④ output
    step(ax, 16.5, 9, "④ 输出", "")
    flow(ax, 17.5, 7, [("4 份合成 1 份  [B, S, 5120]", "#DEEBF7"), ("norm", "#DEEBF7"),
                       ("head  [129280, 5120]", "#DEEBF7"), ("logits  [B, 129280]", "#BDD7EE")])  # fmt: skip

    # ⑤ dspark
    step(ax, 4.5, 9.5, "⑤ DSpark", "投机解码")
    flow(ax, 5.5, 7.5, [("L37–39 的输入\n[B, S, 3 × 5120]", DSPARK), ("main_proj → main_x\n[B, S, 5120]", DSPARK),
                        ("3 层 DSpark Block\n滑窗 + MoE 128 选 3", DSPARK), ("一次草拟 5 个 token\n+ 置信度", DSPARK)],
         size=11)  # fmt: skip
    fig.savefig(os.path.join(OUT, "overview.png"), dpi=100)


def block_figure():
    H = 96.0
    fig, ax = slide(H)
    title(ax, H, "一层 Block：每个部分的输入输出",
          "以 prefill S 个 token 的 decoder 层为例；方括号里的权重形状是 [out, in]，"
          "FP8 为 32×32 块、UE8M0 scale")  # fmt: skip

    # (a) mHC
    xa, wa = 1.5, 36.0
    box(ax, xa, 4, wa, H - 15.5, fc="#F7F7F7", ec="#BFBFBF", lw=1.0, r=1.2, z=1)
    text(ax, xa + wa / 2, H - 14.5, "(a) mHC：子层怎么接", size=14, weight="bold")
    items = [
        ("残差流 x\n[S, 4, 5120]", "#9DC3E6"),
        ("按 pre 加权，4 份合成 1 份\n[S, 5120]", "#DEEBF7"),
        ("norm → 子层\n（Attention 或 MoE）\n[S, 5120]", "#FBE5D6"),
        ("写回 4 份：\nx′[c] = post[c]·y + Σ_j comb[j, c]·x[j]\n[S, 4, 5120]", "#9DC3E6"),
    ]  # fmt: skip
    y = H - 27
    for i, (s, fc) in enumerate(items):
        h = 9.0 if i < 3 else 10.5
        box(ax, xa + 2, y, wa - 4, h, fc=fc, ec="#A6A6A6", lw=1.0)
        text(ax, xa + wa / 2, y + h / 2, s, size=11)
        if i < 3:
            arrow(ax, (xa + wa / 2, y - 0.3), (xa + wa / 2, y - 3.6), color=DARK, lw=1.5, scale=13)
        y -= 13.0 if i < 2 else 15.0
    text(ax, xa + wa / 2, 13.5,
         "pre、post、comb 由 hc_fn [24, 20480]\n从 x 算出（每 token 不同）；\ncomb 用 Sinkhorn 归一成双随机矩阵。\n"
         "每层两次：Attention 一次，MoE 一次",
         size=10.5, color=SUB)  # fmt: skip

    # (b) attention
    xb, wb = 40.0, 80.0
    box(ax, xb, 4, wb, H - 15.5, fc="#F7F7F7", ec="#BFBFBF", lw=1.0, r=1.2, z=1)
    text(ax, xb + wb / 2, H - 14.5, "(b) Attention：x [S, 5120] → [S, 5120]", size=14, weight="bold")
    x0, w0 = xb + 2, wb - 4
    flow(ax, H - 25.5, 6.5, [("x", "#DEEBF7"), ("wq_a\n[1280, 5120]", "#FBE5D6"), ("q_norm", "#DEEBF7"),
                             ("wq_b\n[32768, 1280]", "#FBE5D6"), ("q [S, 64, 512]\n后 64 维 RoPE", "#BDD7EE")],
         x0=x0, width=w0, gap=2.6, size=10.5)  # fmt: skip
    flow(ax, H - 35, 6.5, [("x", "#DEEBF7"), ("wkv\n[512, 5120]", "#FBE5D6"), ("kv_norm", "#DEEBF7"),
                           ("kv [S, 512]\nK = V，只有 1 个头", "#BDD7EE"), ("滑窗：最近\n128 个 token", "#BDD7EE")],
         x0=x0, width=w0, gap=2.6, size=10.5)  # fmt: skip
    flow(ax, H - 44.5, 6.5, [("压缩 KV [n, 512]\nFull 层产生，同组共用", "#C9DAEA"),
                             ("indexer：32 头 × 128 维\n给每个压缩位置打分", "#C9DAEA"),
                             ("选 top-512 个\n压缩位置", "#BDD7EE")],
         x0=x0, width=w0, gap=2.6, size=10.5)  # fmt: skip
    box(ax, x0, H - 55.5, w0, 7.5, fc="#1F4E79", r=0.8)
    text(ax, xb + wb / 2, H - 51.75,
         "sparse_attn：64 个头共用同一组 KV；每个 query 只看 ≤128（滑窗）+ 512（压缩）个位置；\n"
         "每个头另有一个可学习的 attn_sink（只进 softmax 分母）",
         size=11, color="white")  # fmt: skip
    # q, window KV and the selected compressed positions all feed sparse_attn, via a bus on the right
    xbus, ymid = x0 + w0 + 1.0, H - 51.75
    for yy in (H - 22.25, H - 31.75, H - 41.25):
        ax.plot([x0 + w0, xbus], [yy, yy], color="#7F7F7F", lw=1.2, zorder=4)
    ax.plot([xbus, xbus], [H - 22.25, ymid], color="#7F7F7F", lw=1.2, zorder=4)
    arrow(ax, (xbus, ymid), (x0 + w0 + 0.1, ymid), color="#7F7F7F", lw=1.2, scale=10)
    flow(ax, H - 66, 7, [("o [S, 64, 512]\n去掉 RoPE", "#BDD7EE"), ("分 8 组\n[S, 8, 4096]", "#DEEBF7"),
                         ("wo_a：每组\n[1024, 4096]", "#FBE5D6"), ("[S, 8192]", "#DEEBF7"),
                         ("wo_b\n[5120, 8192]", "#FBE5D6"), ("[S, 5120]", "#BDD7EE")],
         x0=x0, width=w0, gap=2.2, size=10.5)  # fmt: skip
    arrow(ax, (xb + 8, H - 55.8), (xb + 8, H - 58.7), color=DARK, lw=1.5, scale=13)
    text(ax, xb + wb / 2, 15.5,
         "滑窗 KV：每层自己的，存 FP8。压缩 KV：Full 层的 compressor 每 r 个 token 合成一个 latent\n"
         "（encoder r = 2，L20 r = 1），存 FP4。这里以 decoder 层为例，压缩 KV 是 L20 产生的那份全局 KV。\n"
         "L0、L1 和 DSpark 层只有滑窗，没有压缩 KV 和 indexer",
         size=10.5, color=SUB)  # fmt: skip

    # (c) moe
    xc, wc = 123.0, 35.5
    box(ax, xc, 4, wc, H - 15.5, fc="#F7F7F7", ec="#BFBFBF", lw=1.0, r=1.2, z=1)
    text(ax, xc + wc / 2, H - 14.5, "(c) MoE：[S, 5120] → [S, 5120]", size=14, weight="bold")
    items = [
        ("x [S, 5120]", "#DEEBF7", 5.0),
        ("gate [384, 5120]\nscore = sqrt(softplus(x·W^T))\n按 score + bias 选 6 个", "#FBE5D6", 10.0),
        ("6 个 routed expert（FP4）\nw1、w3 [2304, 5120]\nSiLU(gate)·up × 路由权重\nw2 [5120, 2304]", "#C9DAEA", 13.0),
        ("+ 1 个 shared expert（FP8）\n同样的 SwiGLU", "#C9DAEA", 7.5),
        ("y [S, 5120]", "#BDD7EE", 5.0),
    ]  # fmt: skip
    y = H - 22
    for i, (s, fc, h) in enumerate(items):
        y -= h
        box(ax, xc + 2, y, wc - 4, h, fc=fc, ec="#A6A6A6", lw=1.0)
        text(ax, xc + wc / 2, y + h / 2, s, size=10.5)
        if i < len(items) - 1:
            arrow(ax, (xc + wc / 2, y - 0.3), (xc + wc / 2, y - 3.2), color=DARK, lw=1.5, scale=13)
        y -= 3.5
    text(ax, xc + wc / 2, 11.5, "权重 = 选中的 score 归一化 × 1.5；\nbias 只影响选谁。\n40 层都是 MoE",
         size=10.5, color=SUB)  # fmt: skip
    fig.savefig(os.path.join(OUT, "block.png"), dpi=100)


BLUE, ORANGE, RED, SWA_BAR, STORE = "#1F4E79", "#ED7D31", "#C00000", "#A6A6A6", "#DEEBF7"


def swa_bars(ax, y):
    for j in range(20):
        box(ax, BX + j * CELL + 0.7, y, CELL - 1.4, 1.5, fc=SWA_BAR, r=0.3, z=3)


def read_line(ax, x, y0, y1):
    ax.plot([x, x], [y0, y1], color="#7F7F7F", lw=1.0, ls=(0, (2, 2)), zorder=3)


def kv_layers():
    H = 82.0
    fig, ax = slide(H)
    title(ax, H, "KV cache 按层：谁写、谁读",
          "每层都有自己的滑窗 KV；压缩 KV 和 index K 由少数层写、一组层共用；"
          "indexer 选出的 top-K 也在层之间复用")  # fmt: skip

    # legend
    y, x = H - 12.6, BX
    box(ax, x, y + 0.25, 4.5, 1.5, fc=SWA_BAR, r=0.3, z=3)
    text(ax, x + 5.5, y + 1.0, "本层的滑窗 KV（最近 128 个 token，FP8）", size=10.5, color=SUB, ha="left")
    x += 43
    box(ax, x, y, 4.5, 2.0, fc=STORE, ec=BLUE, lw=1.0, r=0.3)
    text(ax, x + 5.5, y + 1.0, "共享的压缩 KV + index K（FP4）", size=10.5, color=SUB, ha="left")
    x += 33
    arrow(ax, (x, y + 1.0), (x + 4.5, y + 1.0), color=DARK, lw=1.6, scale=11)
    text(ax, x + 5.5, y + 1.0, "写", size=10.5, color=SUB, ha="left")
    x += 9
    ax.plot([x, x + 4.5], [y + 1.0, y + 1.0], color="#7F7F7F", lw=1.0, ls=(0, (2, 2)))
    text(ax, x + 5.5, y + 1.0, "读（indexer 选的 512 个位置）", size=10.5, color=SUB, ha="left")
    x += 31
    arrow(ax, (x, y + 0.5), (x + 4.5, y + 0.5), color=ORANGE, lw=1.3, rad=-0.5, scale=9)
    text(ax, x + 5.5, y + 1.0, "候选块", size=10.5, color=SUB, ha="left")

    # encoder: three Full layers, each writes the compressed KV its group reads
    step(ax, 40.5, 25.5, "Encoder", "L0–19")
    layer_row(ax, 58, 0)
    swa_bars(ax, 55.8)
    text(ax, BX + CELL, 47.2, "只有滑窗", size=10.5, color=SUB)
    for s in (2, 8, 14):
        xa, xb = BX + s * CELL + 0.25, BX + (s + 6) * CELL - 0.25
        box(ax, xa, 42.5, xb - xa, 7, fc=STORE, ec=BLUE, lw=1.0, r=0.6)
        text(ax, (xa + xb) / 2, 46, f"L{s} 写，L{s}–{s + 5} 读\n压缩 KV + index K：每 2 个 token 一个", size=10)
        arrow(ax, (cell_x(s, 0), 57.9), (cell_x(s, 0), 49.6), color=DARK, lw=1.6, scale=12)
        for i in range(s + 1, s + 6):
            read_line(ax, cell_x(i, 0), 49.6, 55.7)

    # encoder output -> L20 compressor -> the decoder's global KV, around the right edge
    ax.plot([BX + BW, 159, 159], [61, 61, 15.75], color=BLUE, lw=2.0, zorder=4)
    arrow(ax, (159, 15.75), (BX + BW + 0.1, 15.75), color=BLUE, lw=2.0, scale=14)
    text(ax, 157.5, 40.3, "encoder 输出（即 L20 的输入）→ L20 的 compressor 逐 token 投影 → 全局 KV",
         size=11, color=BLUE, weight="medium", ha="right")  # fmt: skip

    # decoder: one global KV for all 20 layers
    step(ax, 9.5, 27, "Decoder", "L20–39")
    layer_row(ax, 28, 20)
    swa_bars(ax, 25.8)
    box(ax, BX + 0.25, 12.5, BW - 0.5, 6.5, fc=STORE, ec=BLUE, lw=1.0, r=0.6)
    text(ax, BX + BW / 2, 15.75,
         "全局 KV + index K：每个 token 一个 latent，由 L20 的 compressor 写；L20–39 都读它",
         size=11)  # fmt: skip
    for i in range(20, 40):
        read_line(ax, cell_x(i, 20), 19.1, 25.7)
    for t in (24, 28, 32, 36):
        d = cell_x(t, 20) - cell_x(20, 20)
        rad = -2 * (1.2 + 0.015 * d) / d  # arc height 1.2 + 0.015 d
        arrow(ax, (cell_x(20, 20), 34.1), (cell_x(t, 20), 34.1), color=ORANGE, lw=1.3, rad=rad, scale=10)

    text(ax, 2, 5.4,
         "• decode 时每个新 token 在每一层读两样：本层滑窗里的最近 128 个 token，"
         "加上所在组共享 KV 里 indexer 选出的 512 个位置。\n"
         "• L20 选 2048 个候选块（每块 8 个位置），L24/28/32/36 只在候选里重选 top-512，其余层直接复用上一次的 top-K。"
         "  全局 KV cache 每 token：3 × (288 + 68) / 2 + (288 + 68) = 890 B",
         size=10.5, color=SUB, ha="left")  # fmt: skip
    fig.savefig(os.path.join(OUT, "kv_layers.png"), dpi=100)


def kv_tokens():
    H = 80.0
    fig, ax = slide(H)
    title(ax, H, "KV cache 按 token：prefill 算哪些，decode 读哪些",
          "一个 S 个 token 的 prompt，接着 decode 位置 S 的 token；"
          "prefill 按 sglang 默认的 decoder SWA bounded replay")  # fmt: skip
    x0, xt, x1, xd0, xd1 = BX, 96.0, 118.0, 134.0, 140.0
    ye0, ye1, yc0, yc1, yd0, yd1 = 13.0, 35.0, 36.5, 40.0, 41.5, 63.5

    def ly(base, layer):
        return base + (layer + 0.5) * 1.1

    step(ax, ye0, ye1 - ye0, "Encoder", "L0–19")
    box(ax, 1.5, yc0, 19.5, yc1 - yc0, fc="#F2F2F2", ec="#BFBFBF", lw=1.0)
    text(ax, 11.25, (yc0 + yc1) / 2, "L20 compressor", size=11, weight="bold")
    step(ax, yd0, yd1 - yd0, "Decoder", "L20–39")

    # encoder: every prompt token; compressed KV of all tokens, SWA KV of the last 128
    rect(ax, x0, ye0, x1 - x0, ye1 - ye0, fc=STORE, ec="#A6A6A6", lw=1.0)
    rect(ax, xt, ye0, x1 - xt, ye1 - ye0, fc="#9DC3E6", ec="#A6A6A6", lw=1.0)
    text(ax, (x0 + xt) / 2, 33.0, "所有 prompt token 都过 encoder", size=12, weight="medium")
    for layer in (2, 8, 14):
        y = ly(ye0, layer)
        ax.plot([x0, x1], [y, y], color=BLUE, lw=2.2, zorder=4)
        text(ax, x0 + 1, y + 1.25, f"L{layer} 的压缩 KV + index K：每 2 个 token 一个，全部保留", size=9.5, color=BLUE,
             ha="left")  # fmt: skip
    text(ax, (xt + x1) / 2, 18.6, "各层滑窗 KV\n（最后 128 个）", size=10)

    # L20 compressor: every prompt token -> the decoder's global KV
    rect(ax, x0, yc0, x1 - x0, yc1 - yc0, fc=BLUE)
    text(ax, (x0 + x1) / 2, (yc0 + yc1) / 2,
         "全局 KV + index K：每个 token 的 encoder 输出经 L20 compressor 投影，全部保留",
         size=10.5, color="white")  # fmt: skip

    # decoder: only the last 128 tokens, windows cut at S-128
    rect(ax, x0, yd0, xt - x0, yd1 - yd0, fc="white", ec="#BFBFBF", lw=1.0, hatch="///")
    text(ax, (x0 + xt) / 2, (yd0 + yd1) / 2,
         "不算：这些 token 在 decoder 层的结果以后没有地方读\n（远处上下文走全局 KV，滑窗只看最近 128 个）",
         size=11.5, bg="white")  # fmt: skip
    rect(ax, xt, yd0, x1 - xt, yd1 - yd0, fc="#9DC3E6", ec="#A6A6A6", lw=1.0)
    text(ax, (xt + x1) / 2, (yd0 + yd1) / 2, "重算最后\n128 个 token\n写各层滑窗 KV", size=10.5)
    ax.plot([xt, xt], [yd0 - 0.4, yd1 + 0.4], color=RED, lw=2.0, ls=(0, (4, 3)), zorder=5)
    text(ax, xt - 1, yd1 + 1.9,
         "重算时 decoder 滑窗不读红线左边（完整 prefill 会读），所以与完整 prefill 数值上不完全相同",
         size=10.5, color=RED, ha="right")  # fmt: skip

    # the decode token and the four KV caches it reads
    box(ax, xd0, ye0, xd1 - xd0, yd1 - ye0, fc=ORANGE, r=0.6)
    text(ax, (xd0 + xd1) / 2, (ye0 + yd1) / 2, "decode token：过全部 40 层", size=11, color="white", rotation=90)
    reads = [
        (ly(yd0, 15), "滑窗：最近 128 个"),
        ((yc0 + yc1) / 2, "全局 KV：选 512 个"),
        (ly(ye0, 17), "滑窗：最近 128 个"),
        (ly(ye0, 8), "压缩 KV：选 512 个"),
    ]
    for y, label in reads:
        arrow(ax, (xd0 - 0.3, y), (x1 + 0.4, y), color=DARK, lw=1.6, scale=13)
        text(ax, (x1 + xd0) / 2, y + 1.3, label, size=9.5, color=DARK)

    # positions
    for x, s in ((x0, "0"), (xt, "S − 128"), (x1, "S − 1"), ((xd0 + xd1) / 2, "S")):
        ax.plot([x, x], [ye0 - 0.2, ye0 - 1.0], color=SUB, lw=1.0)
        text(ax, x, ye0 - 2.3, s, size=10.5, color=SUB)
    text(ax, 144, ye0 - 2.3, "token 位置 →", size=10.5, color=SUB, ha="left")

    text(ax, 2, 5.0,
         "• prefill：所有 token 过 encoder，并经 L20 compressor 写全局 KV；decoder 只算最后 128 个 token。\n"
         "• decode：新 token 过全部 40 层，读四种 KV——encoder / decoder 各层的滑窗（最近 128 个），"
         "以及 encoder 的压缩 KV 和 decoder 的全局 KV（indexer 各选 512 个）。",
         size=10.5, color=SUB, ha="left")  # fmt: skip
    fig.savefig(os.path.join(OUT, "kv_tokens.png"), dpi=100)


ACT, WGT, ATT, CACHE = "#DEEBF7", "#FBE5D6", "#C9DAEA", "#FFF2CC"


def panel(ax, x, w, y0, y1, head):
    box(ax, x, y0, w, y1 - y0, fc="#F7F7F7", ec="#BFBFBF", lw=1.0, r=1.2, z=1)
    text(ax, x + w / 2, y1 - 3.0, head, size=14, weight="bold")


def column(ax, x, w, y, items, gap=3.6, size=10.5):
    """Boxes top to bottom from y, joined by arrows. An item is (text, fill, height[, edge[, text color]])."""
    for i, item in enumerate(items):
        s, fc, h = item[:3]
        ec = item[3] if len(item) > 3 else None
        tc = item[4] if len(item) > 4 else DARK
        y -= h
        box(ax, x, y, w, h, fc=fc, ec=ec or "#A6A6A6", lw=1.6 if ec else 1.0)
        text(ax, x + w / 2, y + h / 2, s, size=size, color=tc)
        if i < len(items) - 1:
            arrow(ax, (x + w / 2, y - 0.3), (x + w / 2, y - gap + 0.3), color=DARK, lw=1.5, scale=13)
        y -= gap


def mla_absorb():
    H = 104.0
    fig, ax = slide(H)
    title(ax, H, "MLA 的吸收：DeepSeek-V3 naive → V3 absorb → V4.1",
          "一层 attention，按每个 token、每个头的形状画；黄框是存进 KV cache 的东西。"
          "c = kv_norm(wkv_a·x 的前 512 维)，k_pe = 后 64 维加 RoPE，各头共用")  # fmt: skip
    rows = (8, 8, 10.5, 10.5, 6, 8)
    fills = (ACT, WGT, CACHE, ATT, ATT, WGT)
    cols = [
        ("(a) V3 naive：先升维，再做 MHA", [
            "q = wq_b(q_norm(wq_a·x))\n[128 头, 128 + 64]",
            "每个 key 都升维（wkv_b）：\nk_nope = W_UK·c，v = W_UV·c，各 [128 头, 128]",
            "KV cache，每 token\nk [128 头, 192] + v [128 头, 128]\n= 40960 个数",
            "score = q·k / √192\n128 个头各有自己的 K、V（MHA）",
            "o = Σ_t p·v  [128 头, 128]",
            "wo [7168, 128×128]\n→ [7168]",
        ]),
        ("(b) V3 absorb：W_UK 并进 q，W_UV 挪到最后", [
            "q_nope [128 头, 128]\nq_pe [128 头, 64]",
            "每个 query 做一次：\nq_c = W_UK^T·q_nope  [128 头, 512]",
            "KV cache，每 token\nc [512] + k_pe [64] = 576 个数\n是 naive 的 1/71",
            "score = (q_c·c + q_pe·k_pe) / √192\n128 个 q 头共用 1 个 KV 头（MQA）\nK 576 维，V 512 维",
            "o_c = Σ_t p·c  [128 头, 512]",
            "每个 query 做一次：\no = W_UV·o_c [128 头, 128] → wo",
        ]),
        ("(c) V4.1：直接按吸收后的形态训练", [
            "q = wq_b(qr)  [64 头, 512]\n最后 64 维加 RoPE",
            "没有 W_UK，q 直接在 latent 空间\nkv = kv_norm(wkv·x) [512]，最后 64 维加 RoPE",
            "KV cache，每 token\n每层滑窗：最近 128 个 kv（FP8）\nFull 层：压缩 latent [512]（FP4）",
            "score = q·kv / √512，另加 attn_sink\n64 个 q 头共用 1 个 KV 头，K = V\n每个 query 只看 128 + 512 个",
            "o = Σ p·kv  [64 头, 512]，去掉 RoPE",
            "没有 W_UV：wo_a 分 8 组（4096 → 1024）\n→ wo_b [5120, 8192]",
        ]),
    ]  # fmt: skip
    for k, (head, texts) in enumerate(cols):
        x = 1.5 + k * 53.0
        panel(ax, x, 51.0, 10, H - 11.5, head)
        items = [(s, fc, h, ORANGE if fc == CACHE else None) for s, fc, h in zip(texts, fills, rows, strict=True)]
        column(ax, x + 2, 47.0, H - 19, items)
    text(ax, 2, 5.0,
         "• naive 和 absorb 数值上完全相等（float64 验证，差 4e-15），只用到结合律："
         "q·(W_UK·c) = (W_UK^T·q)·c，Σ p·(W_UV·c) = W_UV·(Σ p·c)。\n"
         "• RoPE 不能加在 k_nope 上：那样 score = q^T·R(t−s)·W_UK·c，中间的旋转随位置变，"
         "W_UK 就没法并进 q；所以 V3 把 RoPE 单独拆成 64 维。",
         size=10.5, color=SUB, ha="left")  # fmt: skip
    fig.savefig(os.path.join(OUT, "mla_absorb.png"), dpi=100)


def indexer_figure():
    H = 96.0
    fig, ax = slide(H)
    title(ax, H, "Indexer：给每个 query 在压缩 KV 里选 512 个位置",
          "(a) 一个 indexer 怎么打分；"
          "(b) 各层的分工：CSA2 的 Full / Reindex / Reuse，以及 decoder 的分层选择")  # fmt: skip

    # (a) scoring: q, per-head weights and the index K all feed one score, via a bus on the right
    xa, wa = 1.5, 78.0
    panel(ax, xa, wa, 10, H - 11.5, "(a) 打分：q 来自 qr，权重来自 x，K 来自压缩 latent")
    x0, w0 = xa + 2, wa - 6
    rows = [
        [("qr [S, 1280]\nattention 的 q_lora", ACT), ("indexer.wq_b\n[32×128, 1280]", WGT),
         ("q [S, 32, 128]\n后 64 维 RoPE，FP4", ACT)],
        [("x [S, 5120]\nattention 的输入", ACT), ("weights_proj\n[32, 5120]", WGT),
         ("w [S, 32]\n每个头一个权重", ACT)],
        [("latent [t, 512]\nFull 层压缩后、RoPE 前", ACT), ("wk [128, 512]\n→ k_norm → RoPE", WGT),
         ("index K [t, 128]\nFP4，存进 k_cache", CACHE)],
    ]  # fmt: skip
    xbus, ymid = x0 + w0 + 1.5, H - 53.5
    for k, items in enumerate(rows):
        y = H - 26 - 10 * k
        flow(ax, y, 7, items, x0=x0, width=w0, gap=2.6, size=10.5)
        ax.plot([x0 + w0, xbus], [y + 3.5, y + 3.5], color="#7F7F7F", lw=1.2, zorder=4)
    ax.plot([xbus, xbus], [H - 22.5, ymid], color="#7F7F7F", lw=1.2, zorder=4)
    arrow(ax, (xbus, ymid), (x0 + w0 + 0.1, ymid), color="#7F7F7F", lw=1.2, scale=10)
    box(ax, x0, H - 57.5, w0, 8, fc=BLUE)
    text(ax, x0 + w0 / 2, ymid,
         "score[s, t] = Σ_h w[s, h] · ReLU(q[s, h] · K[t])  → [S, t]\n"
         "32 个头共用一个 K（类似 MQA），用 ReLU 而不是 softmax",
         size=10.5, color="white")  # fmt: skip
    arrow(ax, (x0 + w0 / 2, H - 57.8), (x0 + w0 / 2, H - 61.2), color=DARK, lw=1.5, scale=13)
    flow(ax, H - 69, 7, [("还没凑齐的组置 −inf\n（因果）", ACT), ("取 top-512\n按位置排序", ACT),
                         ("topk_idxs [S, 512]\n给本层和后面的层", CACHE)],
         x0=x0, width=w0, gap=2.6, size=10.5)  # fmt: skip
    text(ax, xa + wa / 2, 17.5,
         "每个 query 打分 ≈ 32 × 128 × t 次乘加（FP4）；attention 本身 ≈ 64 × 1024 × 640 次。\n"
         "t 超过约 1 万时 indexer 比 attention 还贵，所以 decoder 用候选池限制后面几层的打分范围",
         size=10.5, color=SUB)  # fmt: skip

    # (b) which layers score, and over which positions
    xb, wb = 82.0, 76.5
    panel(ax, xb, wb, 10, H - 11.5, "(b) 各层的分工")
    (full, tf), (reuse, tr), (reidx, ti) = MODE["Full"], MODE["Reuse"], MODE["Reindex"]
    column(ax, xb + 2, wb - 4, H - 19, [
        ("Encoder Full：L2、L8、L14\n自己压缩（2 合 1）、自己算 index K\n在本组 S/2 个压缩位置上选 top-512",
         full, 10.5, None, tf),
        ("Encoder Reuse：同组后面 5 层\n直接用这 512 个位置和这份压缩 KV", reuse, 8, None, tr),
        ("Decoder Full：L20\n逐 token 投影出全局 KV 和 index K，对全部 t 个位置打分\n"
         "① 每 8 个位置一块，块分 = 块内最高分，留 2048 块作候选池\n② 再选 top-512", full, 13, None, tf),
        ("Decoder Reindex：L24、L28、L32、L36\n用自己的 wq_b、weights_proj，K 仍是 L20 的\n"
         "只在候选池（16384 个位置）里重选 top-512", reidx, 10.5, None, ti),
        ("Decoder Reuse：其余各层\n直接用最近一次选出的 512 个位置", reuse, 8, None, tr),
    ])  # fmt: skip
    text(ax, 2, 5.0,
         "• 候选池让 L24–36 的打分范围固定为 2048 × 8 = 16384 个位置，与上下文长度无关"
         "（参考实现为了简单，仍对全部位置打分后再屏蔽）。L0、L1 只有滑窗，没有 indexer。",
         size=10.5, color=SUB, ha="left")  # fmt: skip
    fig.savefig(os.path.join(OUT, "indexer.png"), dpi=100)


overview()
block_figure()
kv_layers()
kv_tokens()
mla_absorb()
indexer_figure()
