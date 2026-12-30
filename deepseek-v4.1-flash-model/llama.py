## pre-process outside of llama
inputs_id = tokenizer()                                              #[bsz, seq, 1]

## llama modeling
hidden_states = embed_tokens()                                       #[bsz, seq, hidden_size]
residual = hidden_states
hidden_states = input_layernorm(hidden_states)                       #[bsz, seq, hidden_size]


## decoder block of num_hidden_layers
### attention block
q_states = q_proj(hidden_states)                                     #[bsz, seq, head_num*head_size] , hiddend_size = head_num * head_size
k_states = k_proj(hidden_states)                                     #[bsz, seq, kv_head_num*head_size]
v_states = v_proj(hidden_states)                                     #[bsz, seq, kv_head_num*head_size]
q_states,k_states,v_states = q/k/v_states.reshape(bsz, seq, head_num,head_size).transpose(1, 2)
                                                                     #[bsz,head_num, seq, head_size]
q_states,k_states = Rope(q_states, k_states)                          #[bsz,head_num, seq, head_size]
k_states, v_states = past_key_value.update(q_states, v_states)       #[bsz,head_num, seq + past_seq, head_size]
k_states = k_states.transpose(2, 3)                                  #[bsz,head_num, head_size, seq + past_seq]
attn_weight = matmul(q_states, key_states)                           #[bsz,head_num, seq, seq + past_seq]
attn_weight = softmax(attn_weights)                                  #[bsz,head_num, seq, seq +past_seq]
attn_output = matmul(attn_weight, v_states)                          #[bsz, head_num, seq, head_size]
attn_output = attn_output.transpose(1, 2).contiguous()               #[bsz, seq, head_num, head_size]
attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)      #[bsz, seq, head_num*head_size]
attn_output = o_proj(attn_output)                                    #[bsz, seq, hidden_size]
### end of attention
hidden_states = residual + attn_output                               #[bsz, seq, hidden_size]
residual = hidden_states
hidden_states = post_attention_layernorm(hidden_states)              #[bsz, seq, hidden_size]
### MLP block
act_output = silu(gate_proj(hidden_states))                          #[bsz, seq, intermediate_size]
up_output = up_proj(hidden_states)                                   #[bsz, seq, intermediate_size]
mul_output = act_output * up_output                                  #[bsz, seq, intermediate_size]
hidden_states = down_proj(mul_output)                                #[bsz, seq, hidden_size]
### end of MLP
hidden_states = residual + hidden_states                             #[bsz, seq, hidden_size]
## end of decoder


logits = lm_head(hidden_states)                                      #[bsz, seq, vocab_size]
