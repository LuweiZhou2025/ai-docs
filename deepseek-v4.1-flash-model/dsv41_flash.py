## DeepSeek-V4.1-Flash 伪代码。写法参照 llama.py（一步一行，形状写在注释里）和 mla.py（einsum，KV cache 按 start_pos 写入）
## 数字按 config 写死，不追求严谨。配图：images/overview.png（整体）、block.png（一层）、kv_layers.png（KV 谁写谁读）、kv_tokens.png

# /dev/shm/DeepSeek-V4.1-Flash/config.json（text_config 节选）
{
    "vocab_size": 129280,
    "hidden_size": 5120,
    "num_hidden_layers": 40,
    "num_attention_heads": 64,
    "num_key_value_heads": 1,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "q_lora_rank": 1280,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "sliding_window": 128,
    # 每层一个（最后 3 个是 DSpark）：0 只有滑窗；2 每 2 个 token 压成 1 个；1 逐 token 投影
    "compress_ratios": [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
    "kv_source_layer_ids": [2, 8, 14, 20],
    "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 512,
    "candidate_source_layer_id": 20,
    "candidate_topk_blocks": 2048,
    "candidate_block_size": 8,
    "rope_theta": 10000,
    "compress_rope_theta": 160000,
    "rope_scaling": {"rope_type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1,
                     "original_max_position_embeddings": 65536},
    "n_routed_experts": 384,
    "n_shared_experts": 1,
    "num_experts_per_tok": 6,
    "moe_intermediate_size": 2304,
    "scoring_func": "sqrtsoftplus",
    "routed_scaling_factor": 1.5,
    "swiglu_limit": 10.0,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "engram_layer_ids": [1, 14],
    "engram_max_ngram_size": 4,
    "engram_n_heads": 8,
    "engram_head_dim": 256,
    "num_nextn_predict_layers": 3,
    "dspark_block_size": 5,
    "dspark_target_layer_ids": [37, 38, 39],
    "dspark_markov_rank": 256,
    "dspark_n_routed_experts": 128,
    "dspark_num_experts_per_tok": 3,
}
# vision_config：{"num_hidden_layers": 32, "hidden_size": 1024, "num_attention_heads": 16, "intermediate_size": 2816,
#                 "patch_size": 14, "downsample_ratio": 3}


## 层的排布：40 层都是 [mHC -> attention -> mHC -> MoE]，区别只在 attention 的"压缩 KV 从哪来"（5 种，见第 2 节）
##   encoder  SWA      L0, L1                                 只看最近 128 个 token；L1 前加 Engram
##            FULL_2   L2, L8, L14                            每 2 个 token 压成 1 个 KV，自己选 top-512；L14 前加 Engram
##            REUSE    L3-7, L9-13, L15-19                    用本组 FULL_2 层（L2 / L8 / L14）的压缩 KV 和选好的位置
##   decoder  FULL_1   L20                                    把 encoder 输出逐 token 投影成 decoder 的 global KV，选候选块和 top-512
##            REINDEX  L24, L28, L32, L36                     在 L20 的候选块里重新选 top-512
##            REUSE    L21-23, L25-27, L29-31, L33-35, L37-39 用 L20 的 global KV 和最近一次选好的位置
##   DSpark   SWA      mtp.0-2                                投机解码的草稿层（第 9 节）

## 全局：bsz, seq = input_ids.shape；本次 token 的位置是 [start_pos, end_pos)，end_pos = start_pos + seq
##   prefill：start_pos = 0，seq = prompt 长度；decode：seq = 1
## 每层自己的 cache（跨步保存；全局部分合计每 token 890 B）：
##   window_kv_cache    [bsz, 128, 512]            所有层：最近 128 个 token 的 kv，FP8，环形缓冲
##   compress_kv_cache  [bsz, max_seq/ratio, 512]  只有 L2/8/14（ratio 2）和 L20（ratio 1）：压缩 KV，FP4
##   indexer.k_cache    [bsz, max_seq/ratio, 128]  同上：indexer 打分用的 K，FP4
##   滑窗 KV 来自本层 attention 的 wkv；压缩 KV 来自 Full 层的 compressor.wkv，是另一组权重（见 mla_and_new_structures.md 2.5 节）
## 层之间共用（model.py 里的 shared_attn）：FULL / REINDEX 层写，后面的层读；函数里给它们赋值就是写这里
compress_kv = None                                                   #[bsz, t, 512] , 最近一个 FULL 层的 compress_kv_cache[:bsz, :t]，t = end_pos / ratio
index_k = None                                                       #[bsz, t, 128] , 最近一个 FULL 层的 indexer.k_cache[:bsz, :t]
topk_idxs = None                                                     #[bsz, seq, 512] , 最近一个 indexer 选出的位置
candidates = None                                                    #[bsz, seq, t] , bool，L20 选的候选块，L24-36 只在里面选


## 1. INDEX_SCORE：indexer 打分（FULL_2 / FULL_1 / REINDEX 用）。一个小 attention：32 个头，K 各头共用
def INDEX_SCORE(x, qr, index_k):                                     # x [bsz, seq, 5120]：attention 输入；qr [bsz, seq, 1280]：attention 的 q_lora
    q = indexer.wq_b(qr).view(bsz, seq, 32, 128)                     #[bsz, seq, 32, 128] , indexer.wq_b [32*128, 1280]
    apply_rotary_emb(q[..., -64:], freqs_cis[start_pos:end_pos])     #[bsz, seq, 32, 128] , 原地转最后 64 维
    weights = indexer.weights_proj(x)                                #[bsz, seq, 32] , weights_proj [32, 5120]：每个头一个权重
    index_score = einsum("bshd,btd->bsht", q, index_k)               #[bsz, seq, 32, t] , matmul([bsz, seq, 32, 128], [bsz, t, 128])；q、k 都是 FP4
    index_score = (index_score.relu() * weights[..., None]).sum(dim=2)
                                                                     #[bsz, seq, t] , 32 个头按 weights 加权求和
    index_score[~visible] = -inf                                     #[bsz, seq, t] , 因果：一组 token 全部过去后才可见
    return index_score


## 2. attention 的 5 种类型：只差"压缩 KV 从哪来、每个 query 选哪 512 个"（images/kv_layers.png）
##    都返回每个 query 选中的压缩 KV：[bsz, seq, 512, 512]；SWA 层返回 None

### SWA：L0、L1、DSpark 的 3 层
def SWA(x, qr):                                                      # 没有压缩 KV。RoPE 用 rope_theta = 10000、不加 YaRN（其他层用 160000 + YaRN）
    return None

### FULL_2：L2、L8、L14。compressor 每 2 个 token 压成 1 个，indexer 自己选 top-512
def FULL_2(x, qr):                                                   # x：本层 attention 的输入（mHC 合并 + attn_norm 之后）；qr：attention 的 q_lora
    kv = compressor.wkv(x).view(bsz, seq // 2, 2, 512)               #[bsz, seq/2, 2, 512] , compressor.wkv [512, 5120]；相邻 2 个 token 一组
    score = compressor.wgate(x).view(bsz, seq // 2, 2, 512)          #[bsz, seq/2, 2, 512] , compressor.wgate [512, 5120]
    latent = (kv * score.softmax(dim=2)).sum(dim=2)                  #[bsz, seq/2, 512] , 组内逐通道加权；decode 时先存着，凑满 2 个才出 1 个
    latent = compressor.norm(latent)                                 #[bsz, seq/2, 512]
    k = indexer.k_norm(indexer.wk(latent))                           #[bsz, seq/2, 128] , indexer.wk [128, 512]；用 RoPE 之前的 latent
    freqs = freqs_cis[start_pos:end_pos:2]                           #[seq/2, 32] , 第 j 个压缩位置用 token 2j 的位置（decode 凑满一组时是 freqs_cis[start_pos - 1]）
    apply_rotary_emb(k[..., -64:], freqs)                            #[bsz, seq/2, 128]
    apply_rotary_emb(latent[..., -64:], freqs)                       #[bsz, seq/2, 512]
    indexer.k_cache[:bsz, start_pos // 2 : end_pos // 2] = k         #[bsz, max_seq/2, 128] , 写 cache（跨步保存），FP4
    compress_kv_cache[:bsz, start_pos // 2 : end_pos // 2] = latent  #[bsz, max_seq/2, 512] , 写 cache（跨步保存），FP4
    index_k = indexer.k_cache[:bsz, : end_pos // 2]                  #[bsz, t, 128] , cache 的切片：t = end_pos // 2，到目前为止压出的全部位置；只给本层打分用
    compress_kv = compress_kv_cache[:bsz, : end_pos // 2]            #[bsz, t, 512] , cache 的切片：和 index_k 一一对应；同组后面 5 层（REUSE）也读它
    index_score = INDEX_SCORE(x, qr, index_k)                        #[bsz, seq, t]
    topk_idxs = index_score.topk(512).indices                        #[bsz, seq, 512] , 同组后面 5 层也用它
    return gather(compress_kv, topk_idxs)                            #[bsz, seq, 512, 512]

### REUSE：L3-7、L9-13、L15-19；L21-23、L25-27、L29-31、L33-35、L37-39
def REUSE(x, qr):                                                    # 没有 compressor，也没有 indexer
    return gather(compress_kv, topk_idxs)                            #[bsz, seq, 512, 512] , 直接用前面 FULL / REINDEX 层的结果

### FULL_1：只有 L20。compressor 不压缩（ratio 1），把 encoder 输出逐 token 投影成 decoder 的 global KV，再选候选块和 top-512
def FULL_1(x, qr):                                                   # x：L20 的 attention 输入，由 encoder 输出（L19 之后的 hc_states）合并而来
    latent = compressor.norm(compressor.wkv(x))                      #[bsz, seq, 512] , compressor.wkv [512, 5120]；每个 token 一个，没有 wgate
    k = indexer.k_norm(indexer.wk(latent))                           #[bsz, seq, 128] , 用 RoPE 之前的 latent
    freqs = freqs_cis[start_pos:end_pos]                             #[seq, 32] , 每个 token 用自己的位置
    apply_rotary_emb(k[..., -64:], freqs)                            #[bsz, seq, 128]
    apply_rotary_emb(latent[..., -64:], freqs)                       #[bsz, seq, 512]
    indexer.k_cache[:bsz, start_pos:end_pos] = k                     #[bsz, max_seq, 128] , 写 cache（跨步保存），FP4；L24/28/32/36 重选时也读它
    compress_kv_cache[:bsz, start_pos:end_pos] = latent              #[bsz, max_seq, 512] , 写 cache（跨步保存），FP4；L20-39 的长程 KV 全在这里
    index_k = indexer.k_cache[:bsz, :end_pos]                        #[bsz, t, 128] , t = end_pos
    compress_kv = compress_kv_cache[:bsz, :end_pos]                  #[bsz, t, 512]
    index_score = INDEX_SCORE(x, qr, index_k)                        #[bsz, seq, t]
    block_score = index_score.view(bsz, seq, -1, 8).amax(dim=-1)     #[bsz, seq, t/8] , 每 8 个位置一块，块分 = 块内最高分
    candidates = top_blocks(block_score, 2048)                       #[bsz, seq, t] , bool：留 2048 块，展开回 16384 个位置
    topk_idxs = index_score.topk(512).indices                        #[bsz, seq, 512]
    return gather(compress_kv, topk_idxs)                            #[bsz, seq, 512, 512]

### REINDEX：L24、L28、L32、L36。没有 compressor，用 L20 的 index_k，只在 L20 的候选块里重新选 top-512
def REINDEX(x, qr):                                                  # 用本层自己的 indexer.wq_b / weights_proj
    index_score = INDEX_SCORE(x, qr, index_k)                        #[bsz, seq, t] , index_k 是 L20 写的
    index_score[~candidates] = -inf                                  #[bsz, seq, t] , 只在 L20 选的候选块里选
    topk_idxs = index_score.topk(512).indices                        #[bsz, seq, 512] , 后面 3 层 REUSE 用它
    return gather(compress_kv, topk_idxs)                            #[bsz, seq, 512, 512] , compress_kv 仍是 L20 的


## 3. ATTENTION：40 层共用这一段（对照 model.py 的 Attention.forward）；attn 是上面 5 种之一
def ATTENTION(i, x, attn):                                           # i 是层号，下面的权重和 cache 都是第 i 层自己的；x [bsz, seq, 5120]
    qr = q_norm(wq_a(x))                                             #[bsz, seq, 1280] , wq_a [1280, 5120]
    q = wq_b(qr).view(bsz, seq, 64, 512)                             #[bsz, seq, 64, (448+64)] , wq_b [64*512, 1280]
    apply_rotary_emb(q[..., -64:], freqs_cis[start_pos:end_pos])     #[bsz, seq, 64, 512] , 只转最后 64 维
    kv = kv_norm(wkv(x))                                             #[bsz, seq, (448+64)] , wkv [512, 5120]；只有 1 个 KV 头，K = V；只算本步的新 token
    apply_rotary_emb(kv[..., -64:], freqs_cis[start_pos:end_pos])    #[bsz, seq, 512]
    if start_pos == 0:                                               # prefill：本次的 kv 直接参与计算，最后 128 个存进环形缓冲
        window_kv_cache[:bsz] = kv[:, -128:]                         #[bsz, 128, 512] , 写 cache（跨步保存）：FP8，按 pos % 128 放
        win_kv = sliding_window(kv, 128)                             #[bsz, seq, 128, 512] , 临时：每个 query 自己前面 128 个（含自己），直接取本次的 kv
    else:                                                            # decode：seq = 1
        window_kv_cache[:bsz, start_pos % 128] = kv[:, 0]            #[bsz, 128, 512] , 写 cache：覆盖最旧的一个
        win_kv = window_kv_cache[:bsz, None]                         #[bsz, 1, 128, 512] , 读 cache：整个环，已含刚写的这个
    sel_kv = attn(x, qr)                                             #[bsz, seq, 512, 512] , 临时：按 topk_idxs 从压缩 KV cache 里读出的 512 个；SWA 层为 None
    kv = cat([win_kv, sel_kv], dim=2)                                #[bsz, seq, 640, 512] , K 和 V 都是它
    scores = einsum("bshc,bstc->bsht", q, kv) * 512 ** -0.5          #[bsz, seq, 64, 640] , matmul([bsz, seq, 64, 512], [bsz, seq, 640, 512])；64 个头共用 KV
    scores = cat([scores, attn_sink], dim=-1).softmax(dim=-1)        #[bsz, seq, 64, 641] , attn_sink [64]：多一列，只进分母
    o = einsum("bsht,bstc->bshc", scores[..., :640], kv)             #[bsz, seq, 64, 512] , V 也是 kv
    apply_rotary_emb(o[..., -64:], freqs_cis[start_pos:end_pos], inverse=True)
                                                                     #[bsz, seq, 64, 512] , V 带了 RoPE，输出要转回来
    o = o.view(bsz, seq, 8, 4096)                                    #[bsz, seq, 8, 8*512] , 8 组，每组 8 个头
    o = einsum("bsgd,grd->bsgr", o, wo_a.view(8, 1024, 4096))        #[bsz, seq, 8, 1024] , wo_a [8*1024, 4096]：每组只投影自己的 8 个头
    x = wo_b(o.flatten(2))                                           #[bsz, seq, 5120] , wo_b [5120, 8*1024]
    return x

## 对照 DeepSeek-V3 的 MLA（mla.py 里 absorb 的写法）：形式基本一样，每个头都直接在 512 维 latent 上算，K、V 都是这个 latent
##   q      V3  : q_nope = einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :128])，[b,s,128,128] -> [b,s,128,512]；另有 q_pe [b,s,128,64]
##          V4.1: q = wq_b(qr).view(b, s, 64, 512)，没有 wkv_b；RoPE 不单独占 64 维，放在 512 维的最后 64 维里
##   cache  V3  : kv_cache [b,t,512] + pe_cache [b,t,64]
##          V4.1: 只有一份 [b,t,512]（最后 64 维已加 RoPE）
##   打分   V3  : einsum("bshc,btc->bsht", q_nope, kv_cache) + einsum("bshr,btr->bsht", q_pe, pe_cache)
##          V4.1: einsum("bshc,bstc->bsht", q, kv)
##   输出   V3  : einsum("bsht,btc->bshc", scores, kv_cache) -> [b,s,128,512] -> einsum 上 wkv_b[:, -128:] -> [b,s,128,128] -> wo
##          V4.1: einsum("bsht,bstc->bshc", scores, kv) -> [b,s,64,512] -> 去掉 RoPE（V3 的 V 不带 RoPE，不用这步）
##                -> wo_a（8 组，每组 4096 -> 1024）-> wo_b
##   范围   V3  : 前面全部 t 个位置
##          V4.1: 本层最近 128 个 + 压缩 KV 里选的 512 个


## 4. MOE：40 层都是。384 个 routed expert 选 6 个 + 1 个 shared expert
def MOE(x):                                                          # x [bsz, seq, 5120]
    scores = sqrt(softplus(gate(x)))                                 #[bsz, seq, 384] , gate [384, 5120]；scoring_func = sqrtsoftplus
    topk_ids = (scores + gate.bias).topk(6).indices                  #[bsz, seq, 6] , bias 只影响选谁、不进权重；图像 token 用 bias_vl
    topk_w = scores.gather(-1, topk_ids)                             #[bsz, seq, 6]
    topk_w = topk_w / topk_w.sum(-1, keepdim=True) * 1.5             #[bsz, seq, 6] , routed_scaling_factor = 1.5
    y = 0
    for e, w in zip(topk_ids, topk_w):                               # 每个 token 的 6 个 routed expert（FP4）
        gate_out = clamp(experts[e].w1(x), max=10)                   #[bsz, seq, 2304] , w1 [2304, 5120]；swiglu_limit = 10
        up_out = clamp(experts[e].w3(x), -10, 10)                    #[bsz, seq, 2304] , w3 [2304, 5120]
        y += experts[e].w2(w * silu(gate_out) * up_out)              #[bsz, seq, 5120] , w2 [5120, 2304]
    y += shared_experts(x)                                           #[bsz, seq, 5120] , 同样的 SwiGLU（FP8），每个 token 都过
    return y


## 5. BLOCK：一层（images/block.png）。残差流是 4 份（mHC）：4 份合成 1 份进子层，子层输出再写回 4 份
def BLOCK(i, hc_states, pre, attn):                                  # hc_states [bsz, seq, 4, 5120]；pre [bsz, seq, 4] 是上一层算好的
    ### mHC：用 4 份算出 3 组系数（省略 scale、base）
    mixes = hc_attn_fn(rms_norm(hc_states.flatten(2)))               #[bsz, seq, 24] , hc_attn_fn [24, 4*5120]
    pre_ffn = sigmoid(mixes[..., 0:4])                               #[bsz, seq, 4] , 留给本层 MoE 前合并用
    post = 2 * sigmoid(mixes[..., 4:8])                              #[bsz, seq, 4] , attention 输出写回每一份的权重
    comb = sinkhorn(mixes[..., 8:24].view(bsz, seq, 4, 4))           #[bsz, seq, 4, 4] , 旧的 4 份之间怎么混，行和、列和都≈1
    ### mHC：4 份合成 1 份
    x = einsum("bsc,bscd->bsd", pre, hc_states)                      #[bsz, seq, 5120] , 4 份按 pre 加权求和
    ### attention block
    x = ATTENTION(i, attn_norm(x), attn)                             #[bsz, seq, 5120]
    ### end of attention
    ### mHC：写回 4 份，第 c 份 = post[c] * x + Σ_j comb[j, c] * 旧的第 j 份（相当于 residual + attn_output）
    hc_states = post[..., None] * x[:, :, None] + einsum("bsjc,bsjd->bscd", comb, hc_states)
                                                                     #[bsz, seq, 4, 5120]
    ### mHC：MoE 前再算一次系数，再合成 1 份
    mixes = hc_ffn_fn(rms_norm(hc_states.flatten(2)))                #[bsz, seq, 24] , hc_ffn_fn [24, 4*5120]
    pre_next = sigmoid(mixes[..., 0:4])                              #[bsz, seq, 4] , 留给下一层 attention 前合并用
    post = 2 * sigmoid(mixes[..., 4:8])                              #[bsz, seq, 4]
    comb = sinkhorn(mixes[..., 8:24].view(bsz, seq, 4, 4))           #[bsz, seq, 4, 4]
    x = einsum("bsc,bscd->bsd", pre_ffn, hc_states)                  #[bsz, seq, 5120]
    ### MoE block
    x = MOE(ffn_norm(x))                                             #[bsz, seq, 5120]
    ### end of MoE
    hc_states = post[..., None] * x[:, :, None] + einsum("bsjc,bsjd->bscd", comb, hc_states)
                                                                     #[bsz, seq, 4, 5120]
    return hc_states, pre_next


## 6. ENGRAM：L1、L14 的 BLOCK 之前。按 n-gram 查表，把查到的向量加进 4 份残差流
def ENGRAM(hc_states, input_ids):                                    # hc_states [bsz, seq, 4, 5120]；input_ids [bsz, seq]
    hash_ids = ngram_hash(input_ids)                                 #[bsz, seq, 24] , 以每个位置结尾的 2/3/4-gram，各 8 个哈希；只看 token id
    e = engram_embed(hash_ids).flatten(-2)                           #[bsz, seq, 24*256] , 表约 3.84 亿行 × 256 维（FP8）
    kv = engram_wkv(e)                                               #[bsz, seq, 25600] , engram.wkv [(4+1)*5120, 6144]
    key, value = kv.split([4 * 5120, 5120], dim=-1)                  #[bsz, seq, 20480] [bsz, seq, 5120] , 每份残差流一个 key，4 份共用一个 value
    key = key.view(bsz, seq, 4, 5120)                                #[bsz, seq, 4, 5120]
    dot = einsum("bscd,bscd->bsc", rms_norm(hc_states), rms_norm(key)) / sqrt(5120)
                                                                     #[bsz, seq, 4] , 每份残差流和自己的 key 的相似度（省略 q_weight、k_weight）
    gate = sigmoid(sign(dot) * sqrt(abs(dot)))                       #[bsz, seq, 4]
    hc_states = hc_states + gate[..., None] * value[:, :, None]      #[bsz, seq, 4, 5120]
    return hc_states


## 7. VISION：图像先过 ViT 和 aligner，结果替换输入序列里的图像 token
def VISION(image):                                                   # image [3, H, W]
    patches = split_into_patches(image, 14)                          #[n, 588] , n = (H/14)·(W/14) 个 patch，588 = 3·14·14
    x = patch_embed(patches)                                         #[n, 1024] , patch_embed [1024, 588]
    for layer in range(32):                                          # 32 层普通 pre-norm Transformer，整张图内双向注意力
        q, k, v = wqkv(norm1(x)).chunk(3)                            #[n, 1024] , wqkv [3072, 1024]
        q, k, v = q/k/v.reshape(n, 16, 64)                           #[n, 16, 64] , 16 个头 × 64 维
        q, k = Rope2D(q, k)                                          #[n, 16, 64] , 按 patch 的行号、列号旋转
        attn_output = softmax(q @ k.T / 8) @ v                       #[n, 16, 64] , 没有因果 mask
        x = x + wo(attn_output.reshape(n, 1024))                     #[n, 1024] , wo [1024, 1024]
        gate, up = w1(norm2(x)).chunk(2)                             #[n, 2816] , w1 [5632, 1024]：gate 和 up 拼在一起
        x = x + w2(silu(gate) * up)                                  #[n, 1024] , w2 [1024, 2816]
    x = norm(x)                                                      #[n, 1024]
    x = merge_3x3(x)                                                 #[n/9, 9216] , 相邻 3×3 个 patch 拼成一个
    image_embeds = aligner.w2(gelu(aligner.w1(x)))                   #[n/9, 5120] , aligner.w1 [5120, 9216]，aligner.w2 [5120, 5120]
    return image_embeds


## 8. 整个模型：40 层按顺序写出来（images/overview.png）

## pre-process outside of model
input_ids = tokenizer(text)                                          #[bsz, seq]
image_embeds = VISION(image)                                         #[n_img, 5120] , 第 7 节

## embedding
hidden_states = embed_tokens(input_ids)                              #[bsz, seq, 5120] , embed_tokens [129280, 5120]
hidden_states[image_pos] = image_embeds                              #[bsz, seq, 5120] , 图像占位 token 换成图像特征
hc_states = hidden_states.repeat(4)                                  #[bsz, seq, 4, 5120] , mHC：残差流始终存 4 份
pre = [1, 0, 0, 0]                                                   #[bsz, seq, 4] , L0 合并时只取第 0 份（此时 4 份相同）

## encoder：L0-19，所有 token 都过
hc_states, pre = BLOCK(0, hc_states, pre, SWA)                       #[bsz, seq, 4, 5120] , L0
hc_states = ENGRAM(hc_states, input_ids)                             #[bsz, seq, 4, 5120] , L1 之前
hc_states, pre = BLOCK(1, hc_states, pre, SWA)                       #[bsz, seq, 4, 5120] , L1
hc_states, pre = BLOCK(2, hc_states, pre, FULL_2)                    #[bsz, seq, 4, 5120] , L2：第 1 组，压缩并选位置
for i in range(3, 8):
    hc_states, pre = BLOCK(i, hc_states, pre, REUSE)                 #[bsz, seq, 4, 5120] , L3-7：用 L2 的
hc_states, pre = BLOCK(8, hc_states, pre, FULL_2)                    #[bsz, seq, 4, 5120] , L8：第 2 组
for i in range(9, 14):
    hc_states, pre = BLOCK(i, hc_states, pre, REUSE)                 #[bsz, seq, 4, 5120] , L9-13：用 L8 的
hc_states = ENGRAM(hc_states, input_ids)                             #[bsz, seq, 4, 5120] , L14 之前
hc_states, pre = BLOCK(14, hc_states, pre, FULL_2)                   #[bsz, seq, 4, 5120] , L14：第 3 组
for i in range(15, 20):
    hc_states, pre = BLOCK(i, hc_states, pre, REUSE)                 #[bsz, seq, 4, 5120] , L15-19：用 L14 的

## decoder：L20-39（images/kv_tokens.png）
## decoder 的长程 KV 只有 L20 的 compress_kv_cache，它只依赖 encoder 输出；decoder 各层自己只存 128 个 token 的 window_kv_cache。
## 所以 prefill 时 sglang 默认只让最后 128 个 token 过 L20-39（近似，和完整 prefill 数值上不完全相同）；decode 时 seq = 1
hc_states, pre = BLOCK(20, hc_states, pre, FULL_1)                   #[bsz, seq, 4, 5120] , L20：写 global KV，选候选块
for i in range(21, 24):
    hc_states, pre = BLOCK(i, hc_states, pre, REUSE)                 #[bsz, seq, 4, 5120] , L21-23：用 L20 选的
hc_states, pre = BLOCK(24, hc_states, pre, REINDEX)                  #[bsz, seq, 4, 5120] , L24
for i in range(25, 28):
    hc_states, pre = BLOCK(i, hc_states, pre, REUSE)                 #[bsz, seq, 4, 5120] , L25-27：用 L24 选的
hc_states, pre = BLOCK(28, hc_states, pre, REINDEX)                  #[bsz, seq, 4, 5120] , L28
for i in range(29, 32):
    hc_states, pre = BLOCK(i, hc_states, pre, REUSE)                 #[bsz, seq, 4, 5120] , L29-31：用 L28 选的
hc_states, pre = BLOCK(32, hc_states, pre, REINDEX)                  #[bsz, seq, 4, 5120] , L32
for i in range(33, 36):
    hc_states, pre = BLOCK(i, hc_states, pre, REUSE)                 #[bsz, seq, 4, 5120] , L33-35：用 L32 选的
hc_states, pre = BLOCK(36, hc_states, pre, REINDEX)                  #[bsz, seq, 4, 5120] , L36
main_hidden = []
for i in range(37, 40):
    main_hidden.append(hc_states.mean(dim=2))                        #[bsz, seq, 5120] , 本层输入的 4 份取平均，给 DSpark
    hc_states, pre = BLOCK(i, hc_states, pre, REUSE)                 #[bsz, seq, 4, 5120] , L37-39：用 L36 选的

## output
hidden_states = einsum("bsc,bscd->bsd", pre, hc_states)              #[bsz, seq, 5120]
hidden_states = norm(hidden_states)                                  #[bsz, seq, 5120]
logits = lm_head(hidden_states[:, -1])                               #[bsz, 129280] , lm_head [129280, 5120]，不和 embed 共享


## 9. DSPARK：投机解码。decode 时主模型每走一步，用 3 层 mtp 一次草拟 5 个 token
def DSPARK(main_hidden, token):                                      # main_hidden：L37-39 的输入，各 [bsz, P, 5120]，P ≤ 128 个最近位置
    main_x = main_proj(concat(main_hidden, dim=-1))                  #[bsz, P, 5120] , main_proj [5120, 15360]，输入 [bsz, P, 15360]
    main_x = main_norm(main_x)                                       #[bsz, P, 5120]
    hidden_states = embed_tokens([token, noise, noise, noise, noise])
                                                                     #[bsz, 5, 5120] , token 是主模型刚采样的；noise 是占位 token
    hc_states, pre = hidden_states.repeat(4), [1, 0, 0, 0]           #[bsz, 5, 4, 5120]
    for i in range(3):                                               # 3 层（mtp.0-2），结构同 BLOCK，attention 用 SWA，但有两处不同：
        hc_states, pre = BLOCK(40 + i, hc_states, pre, SWA)          #[bsz, 5, 4, 5120] , KV = wkv(main_x) 的 P 个 + 块内 5 个（块内互相可见）；MoE 是 128 选 3 + shared
    hidden_states = norm(einsum("bsc,bscd->bsd", pre, hc_states))    #[bsz, 5, 5120]
    logits = lm_head(hidden_states)                                  #[bsz, 5, 129280] , 和主模型共用 lm_head
    prev = token
    for t in range(5):                                               # 逐个加上前一个 token 的 Markov 偏置再采样
        m_embed[t] = markov_embed(prev)                              #[bsz, 256] , markov_embed [129280, 256]
        draft[t] = sample(logits[:, t] + markov_head(m_embed[t]))    #[bsz] , markov_head [129280, 256]
        prev = draft[t]
    confidence = confidence_head(concat(hidden_states, m_embed))     #[bsz, 5] , 输入 [bsz, 5, 5120 + 256]；每个草稿 token 的置信度
    return draft, confidence                                         #[bsz, 5] [bsz, 5]

## decode 时每一步：主模型算完 logits 后，DSpark 接着草拟 5 个，下一步由主模型一起验证
draft, confidence = DSPARK(main_hidden, sample(logits))              #[bsz, 5] [bsz, 5] , main_hidden 只取最近 128 个位置
