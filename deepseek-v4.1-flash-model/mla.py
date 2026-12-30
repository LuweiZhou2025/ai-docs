
# https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/configs/config_236B.json

{
    "vocab_size": 102400,
    "dim": 5120,
    "inter_dim": 12288,
    "moe_inter_dim": 1536,
    "n_layers": 60,
    "n_dense_layers": 1,
    "n_heads": 128,
    "n_routed_experts": 160,
    "n_shared_experts": 2,
    "n_activated_experts": 6,
    "n_expert_groups": 8,
    "n_limited_groups": 3,
    "route_scale": 16.0,
    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128
}

# https://medium.com/@zaiinn440/mha-vs-mqa-vs-gqa-vs-mla-c6cf8285bbec

class Attention(nn.Module):
    def __init__(self, model_args: MOEConfig):
        super().__init__()
        d_model = model_args.d_model
        self.num_heads = model_args.num_heads
        self.head_dim = model_args.d_model // model_args.num_heads
        self.attn_dropout = nn.Dropout(model_args.dropout)
        self.res_dropout = nn.Dropout(model_args.dropout)
        self.flash_attn = hasattr(torch.nn.functional, "scaled_dot_product_attention")

        self.q_lora_rank = model_args.q_lora_rank
        self.qk_rope_head_dim = model_args.qk_rope_head_dim
        self.kv_lora_rank = model_args.kv_lora_rank
        self.v_head_dim = model_args.v_head_dim
        self.qk_nope_head_dim = model_args.qk_nope_head_dim
        self.q_head_dim = model_args.qk_nope_head_dim + model_args.qk_rope_head_dim
        self.q_a_proj = nn.Linear(d_model, model_args.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(model_args.q_lora_rank)
        self.q_b_proj = nn.Linear(model_args.q_lora_rank, self.num_heads * self.q_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(d_model,model_args.kv_lora_rank + model_args.qk_rope_head_dim,bias=False,)
        self.kv_a_layernorm = RMSNorm(model_args.kv_lora_rank)
        self.kv_b_proj = nn.Linear(model_args.kv_lora_rank,self.num_heads * (self.q_head_dim - self.qk_rope_head_dim +
            self.v_head_dim),bias=False,)
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim,d_model, bias=False,)


    # Naive implementation, the low rank q, k, v would be tranformed back to normal qkv and implment the normal attention. Like the naive implementation.
    def forward(self, x: torch.Tensor, mask: torch.Tensor, freqs_cis) -> torch.Tensor:
        batch, seq_len, d_model = x.shape
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))#[b, q_len, head*(128+64)]
        q = q.view(batch, seq_len, self.num_heads, self.q_head_dim).transpose(1, 2) #[b, heads, seq_len, (128+64)]
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1) #[b, heads, seq_len, 128], #[b, heads, q_len, 64]
        compressed_kv = self.kv_a_proj_with_mqa(x)#[b, seq_len, 512+64]
        compressed_kv, k_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1) #[b, seq_len, 512], [b, seq_len, 64]
        k_pe = k_pe.view(batch, seq_len, 1, self.qk_rope_head_dim).transpose(1, 2)#[b,1,seq_len,64]
        kv = (self.kv_b_proj(self.kv_a_layernorm(compressed_kv))
            .view(batch, seq_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            .transpose(1, 2))                                                                    #[b, heads, seq_len, 256]
        k_nope, value_states = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1) #[b, heads, seq_len, 128], [b, heads, seq_len, 128]
        kv_seq_len = value_states.shape[-2]
        q_pe, k_pe = apply_rope(q_pe, k_pe, freqs_cis)  #[b,heads,seq_len,64], [b,1,seq_len,64]
        k_pe = k_pe.transpose(2, 1) # no needed? arleary transpoded to [b,1,seq_len,64]
        q_pe = q_pe.transpose(2, 1) # no needed? arleary transpoded to [b,heads ,seq_len,64]
        query_states = k_pe.new_empty(batch, self.num_heads, seq_len, self.q_head_dim)
        query_states[:, :, :, : self.qk_nope_head_dim] = q_nope
        query_states[:, :, :, self.qk_nope_head_dim :] = q_pe
        key_states = k_pe.new_empty(batch, self.num_heads, seq_len, self.q_head_dim)
        key_states[:, :, :, : self.qk_nope_head_dim] = k_nope
        key_states[:, :, :, self.qk_nope_head_dim :] = k_pe
        attn_mtx = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        attn_mtx = attn_mtx + mask[:, :, :seq_len, :seq_len]
        attn_mtx = F.softmax(attn_mtx.float(), dim=-1).type_as(key_states)
        attn_mtx = self.attn_dropout(attn_mtx)
        output = torch.matmul(attn_mtx, value_states)  # (batch, n_head, seq_len, head_dim)
        output = output.transpose(1, 2).contiguous().view(batch, seq_len, self.num_heads * self.v_head_dim)
        # final projection into the residual stream
        output = self.o_proj(output)
        output = self.res_dropout(output)
        return output
    }


# The deepseek has naive implmentation and opt implmentaion of absorbing the ranking-up K, V matmul into queray.
https://github.com/deepseek-ai/DeepSeek-V3/blob/a157077c611884f870f02307c746fa4a4b5a3e62/inference/model.py#L480

        if self.q_lora_rank == 0:
            q = self.wq(x)
        else:
            q = self.wq_b(self.q_norm(self.wq_a(x)))               #[b, seq, heads, (128+64)]
        q = q.view(bsz, seqlen, self.n_local_heads, self.qk_head_dim)   #[b, seq, heads, (128+64)]
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)   #[b, seq, heads, 128], [b, seq, heads, 64]
        q_pe = apply_rotary_emb(q_pe, freqs_cis)                  #[b, seq, heads, 64]
        kv = self.wkv_a(x)                                        #[b, seq, (512 + 64)]
        kv, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1) #[b, seq, 512], [b, seq, 64],
        k_pe = apply_rotary_emb(k_pe.unsqueeze(2), freqs_cis) # [b, seq, 64]
        if attn_impl == "naive":
            q = torch.cat([q_nope, q_pe], dim=-1)      #[b, seq, heads, (128+64)]
            kv = self.wkv_b(self.kv_norm(kv))          #[b, seq, heads, (128+128)]
            kv = kv.view(bsz, seqlen, self.n_local_heads, self.qk_nope_head_dim + self.v_head_dim)   #[b, seq, heads, (128+128)]
            k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)  #[b, seq, heads, 128], [b, seq, heads, 128]
            k = torch.cat([k_nope, k_pe.expand(-1, -1, self.n_local_heads, -1)], dim=-1)  #[b, seq, heads, (128+64)]
            self.k_cache[:bsz, start_pos:end_pos] = k
            self.v_cache[:bsz, start_pos:end_pos] = v
            scores = torch.einsum("bshd,bthd->bsht", q, self.k_cache[:bsz, :end_pos]) * self.softmax_scale  # Q*Trposed(K)
        else:
            wkv_b = self.wkv_b.weight if self.wkv_b.scale is None else weight_dequant(self.wkv_b.weight, self.wkv_b.scale, block_size) #linear weight is [heads*(128+128), 512]
            wkv_b = wkv_b.view(self.n_local_heads, -1, self.kv_lora_rank) #linear weight is [heads, (128+128), 512]
            q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim]) #matmul ([b, seq, heads, 128] , [heads, 128, 512]) = [b, seq, heads, 512], `c` means compressed.  Absoring the wkv_b into q_nope. qpe would not absorb.
            self.kv_cache[:bsz, start_pos:end_pos] = self.kv_norm(kv) ##[b, seq, 512]
            self.pe_cache[:bsz, start_pos:end_pos] = k_pe.squeeze(2) ##  [b, seq, 64]
            scores = (torch.einsum("bshc,btc->bsht", q_nope, self.kv_cache[:bsz, :end_pos]) + # matmul([b, q_seq, heads, 512], [b, k_seq, 512]) = [b,q_seq, head, k_seq].
                      torch.einsum("bshr,btr->bsht", q_pe, self.pe_cache[:bsz, :end_pos])) * self.softmax_scale #matmul([b, q_seq, heads, 64], [b, k_seq, 64]) = [b,q_seq, head, k_seq]

        if mask is not None:
            scores += mask.unsqueeze(1)
        scores = scores.softmax(dim=-1, dtype=torch.float32).type_as(x)
        if attn_impl == "naive":
            x = torch.einsum("bsht,bthd->bshd", scores, self.v_cache[:bsz, :end_pos])
        else:
            x = torch.einsum("bsht,btc->bshc", scores, self.kv_cache[:bsz, :end_pos])      # matmul([b,q_seq, head, k_seq],  [[b, seq, 512]]) = [b,q_seq,head,512]
            x = torch.einsum("bshc,hdc->bshd", x, wkv_b[:, -self.v_head_dim:]) # matmul([b,q_seq,head,512],  [[b, 128, 512]]) = [b,q_seq,head,128]
        x = self.wo(x.flatten(2))
        return x
