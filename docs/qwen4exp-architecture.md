# Qwen3.8-Flash-Next (`qwen4exp`): the per-token computation, its state, and how it fits the cache

This is the specification the device forward pass is to be built from. It was transcribed from
upstream llama.cpp (`/data/cache/bonsai/ref/llama.cpp-up` at `8c447d5`: `src/models/qwen4exp.cpp`,
`src/llama-memory-hybrid-idx.cpp` (the k-pool layout of the indexer), `src/llama-kv-cache.cpp`
(`ext.tok`, `ext.x/y`), `src/models/delta-net-base.cpp`, `src/llama-graph.cpp` `build_moe_ffn`,
`ggml/src/ggml-cpu/ops.cpp` (`gated_delta_net`, `lightning_indexer`, `top_k`, `rope` with
`IMROPE`)), read a second time in the HF transformers implementation
(`transformers/models/qwen4_exp/modeling_qwen4_exp.py`, with vLLM's `vllm/models/qwen4_exp/`;
differences in section 10), and implemented in plain f32 in `crates/decodrs-model/src/qwen4/`
(the CPU reference, `Qwen4Model`). Section 11 says how the CPU reference was verified.

Files (both `general.architecture = qwen4exp`, 48 blocks, the same graph):

* general: `.../general/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-0000{1,2}-of-00002.gguf`, 512 experts;
* coder: `.../coder/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-0000{1,2}-of-00002.gguf`, 256 experts.

Shard 1 holds the metadata and every tensor but one; shard 2 (28.8 GB, the same file for both
builds) holds only `per_layer_token_embd.weight`. Shard 1 has `split.count = 2`,
`split.tensors.count = 1224`; shard `n` is found by llama.cpp's naming rule
`<prefix>-%05d-of-%05d.gguf` (`qwen4/split.rs`).

## 1. Notation

* `T` tokens per call at positions `p = n_past .. n_past + T` (absolute, from 0; no BOS is added).
* Activations are token-major `[T][width]` (the memory layout of a ggml tensor `[width, T]`).
* A weight with GGUF dims `[n_in, n_out]` is `n_out` rows of `n_in`: `W(x)[r] = sum_i W[r][i] x[i]`.
  Expert tensors `[n_in, n_out, n_expert]`: expert `e` = rows `e*n_out .. (e+1)*n_out`.
  **No projection has a bias.**
* `norm_w(x)` = RMS norm, eps 1e-6 (`9.9999997e-7`, `attention.layer_norm_rms_epsilon`) inside the
  root, times `w`: `x / sqrt(mean(x^2) + eps) * w`. The converter folded every `(1 + w)` gamma of
  the checkpoint into `w`: use the stored values as they are.
* `gnorm_w(x)` = the **grouped** norm of the hyper-connection streams: `x` is `[hc][n_embd]`, each
  stream normalised over its own 2560 values, then times the matching slice of `w` (`[hc][n_embd]`,
  stored flat as `[10240]`).
* `sigmoid(x) = 1/(1+e^-x)`, `silu(x) = x sigmoid(x)`, `softplus(x) = x > 20 ? x : ln(1+e^x)`.
* RoPE `rope_p(x)`: NeoX pairing `(x[i], x[i+32])`, `i < 32`, on the first `n_rot = 64` elements of
  a head (the rest untouched), angle `p * theta_i`, `theta_i = 1e7^(-2i/64)` computed as ggml does
  (`theta_scale = powf(base, -2/n_rot)`, repeated f32 multiplication: `ops::rope_table`).
  The model's RoPE is `IMROPE` with `dimension_sections = [11, 11, 10, 0]` over the 32 pairs; for
  text every one of the four position components is `p` (llama.cpp expands a token's position to
  `[p, p, p, 0]`; the 4th section is empty), so every pair rotates by `p`: plain RoPE. Images
  (not supported here) would differ.

## 2. Hyper-parameters (general build; coder differs only in `n_expert = 256`)

| name | value | GGUF key (`qwen4exp.`…) |
|---|---|---|
| `n_vocab` | 248320 | `token_embd` rows (tokenizer: gpt2 / pre `qwen35`) |
| `n_embd` | 2560 | `embedding_length` |
| `n_layer` | 48 (no MTP block in these files) | `block_count` |
| full-attention blocks | 3, 7, 11, …, 47 (`(il+1) % 4 == 0`), 12 blocks | `full_attention_interval = 4` |
| recurrent (GDN) blocks | the other 36 | |
| `n_head` / `n_head_kv` / `head_dim` | 24 / 2 / 256 | `attention.head_count(_kv)`, `key_length` = `value_length` |
| GQA | query head `h` reads kv head `h / 12` | |
| RoPE | `n_rot` 64, base 1e7, IMROPE sections [11, 11, 10, 0] | `rope.*` |
| indexer | 4 heads, key 128, `top_k` 2048 | `attention.indexer.*` |
| compress ratio (k-pool `R`) | 4 on every full-attention block, 0 elsewhere | `attention.compress_ratios` |
| hyper-connections | `hc` = 4 streams, low rank 320 | `hyper_connection.count`, `.low_rank` |
| GDN | conv kernel 4, state 128, 16 k-heads (`group_count`), 48 v-heads (`time_step_rank`), inner 6144 | `ssm.*` |
| MoE | 512 experts (coder 256), 10 used, hidden 640; shared expert hidden 640 | `expert_*` |
| `expert_weights_scale` | absent (= unscaled) | |
| PLE | layer 1; n-gram 3, 8 heads per n-gram (16 heads); row 160; conv kernel 4; EOS 248044; image 248056 | `ple.*`, `embedding_length_per_layer_input` |
| PLE multipliers | [23703573157769, 20109073645365, 8052911324071] (u64) | `ple.layer_multipliers` |
| PLE head offsets / sizes | 16 primes from 20000003 up, offsets = running sums (last head: 300001275 + 20000171) | `ple.head_offsets`, `ple.head_vocab_sizes` |

The tokenizer's EOS is 248046 (`<|im_end|>`); the PLE EOS is 248044 (`<|endoftext|>`, also BOS
and padding). They are different tokens: only 248044 cuts the n-gram window.

## 3. Tensors

Per block `il` (`blk.il.`), dims in GGUF order; types of the general build (mixed precision: the
type of a given tensor varies by block, any of the listed types can occur):

| tensor | dims | types | use |
|---|---|---|---|
| `hc_attn_norm`, `hc_ffn_norm` | [10240] | F32 | grouped-norm gamma `[4][2560]` of the two mixers |
| `hc_attn_down`, `hc_ffn_down` | [10240, 320] | BF16 | mixer down projection |
| `hc_attn_up`, `hc_ffn_up` | [320, 10240] | BF16 | mixer up projection (gate logits per stream and channel) |
| `hc_attn_inject`, `hc_ffn_inject` | [10240, 4] | BF16 | combine weights, one per stream |
| GDN `attn_qkv` | [2560, 10240] | Q3_K IQ4_XS Q4_K Q2_0 | conv input `[q 2048 | k 2048 | v 6144]` |
| GDN `attn_gate` | [2560, 6144] | Q3_K IQ4_XS Q2_0 Q4_K | output gate `z` |
| GDN `ssm_beta`, `ssm_alpha` | [2560, 48] | BF16 | write gate, decay logit |
| GDN `ssm_conv1d` | [4, 10240] | F32 | depthwise taps `[channel][4]`, tap 3 = current token |
| GDN `ssm_dt.bias`, `ssm_a` | [48] | F32 | decay bias; `ssm_a = -exp(A_log)` |
| GDN `ssm_norm` | [128] | F32 | per-head output norm |
| GDN `ssm_out` | [6144, 2560] | IQ4_XS Q4_K Q5_K Q3_K Q6_K | output |
| attn `attn_q` | [2560, 12288] | Q3_K IQ4_XS Q2_0 | per head `[query 256 | gate 256]` interleaved |
| attn `attn_k`, `attn_v` | [2560, 512] | IQ4_XS Q3_K Q4_K Q5_K Q6_K | 2 kv heads |
| attn `attn_q_norm`, `attn_k_norm` | [256] | F32 | per-head norms |
| attn `attn_output` | [6144, 2560] | Q4_K Q6_K Q5_K | output |
| attn `indexer.q_proj` | [2560, 512] | BF16 | 4 indexer query heads of 128 |
| attn `indexer.k_proj` | [2560, 128] | BF16 | one raw indexer key |
| attn `indexer.q_norm`, `indexer.k_norm` | [128] | F32 | |
| `ffn_gate_inp` | [2560, 512] | BF16 | router |
| `ffn_up_exps`, `ffn_gate_exps` | [2560, 640, 512] | Q2_0 (coder: IQ4_NL IQ3_XXS IQ2_S IQ3_S Q2_0) | experts |
| `ffn_down_exps` | [640, 2560, 512] | same | |
| `ffn_up_shexp`, `ffn_gate_shexp` | [2560, 640] | Q2_0 Q3_K IQ4_XS Q4_K Q5_K Q6_K | shared expert |
| `ffn_down_shexp` | [640, 2560] | Q2_0 Q4_0 Q5_0 IQ4_NL Q8_0 | |
| `ffn_gate_inp_shexp` | [2560] | BF16 | shared-expert gate (one logit) |
| block 1 only: `ple_key` | [2560, 10240] | Q2_0 | n-gram key, one per stream |
| `ple_value` | [2560, 2560] | BF16 | n-gram value |
| `ple_norm_key`, `ple_norm_query`, `ple_norm_conv` | [10240] | F32 | grouped-norm gammas |
| `ple_conv1d` | [4, 10240] | F16 | depthwise taps `[channel][4]`, tap 3 = current token |

Model level: `token_embd` [2560, 248320] Q3_K (coder IQ4_XS); `output` [2560, 248320] Q5_K (coder
Q6_K); `output_hc_norm` [10240] F32, `output_hc_down` [10240, 320] BF16, `output_hc_up`
[320, 10240] BF16 (the final mixer; **there is no `output_norm`**); shard 2:
`per_layer_token_embd` [160, 320001536] IQ4_NL (90 bytes per row; 320001446 rows are addressed,
the rest is padding to a multiple of 128).

Q2_0 (ggml type 42): blocks of 64 weights, 18 bytes: f16 `d`, 16 bytes of 2-bit codes, element
`j` in bits `2(j%4)` of byte `j/4`, `w = (code - 1) * d` (codes -1, 0, +1, +2). The other formats
are ggml's (`decodrs-gguf`: `quant_small.rs`, `quant_k_more.rs`, `quant_iq.rs`, `quant.rs`).

## 4. The forward pass

```text
res = [e, e, e, e],  e = token_embd[tok]                              [4][2560], f32
for il in 0..48:
    if il == 1:  res = ple_block(res, ngram_embedding(tok, window))   (section 5.2)
    (cur, inj) = mix(res, hc_attn)                                     (5.1)
    out = il % 4 == 3 ? attention(cur) : gdn(cur)                      (5.4 / 5.3)
    res = combine(res, out, inj)
    (cur, inj) = mix(res, hc_ffn)
    res = combine(res, moe(cur), inj)                                  (5.5)
logits = output( mix(res, output_hc).cur )                             [248320]
```

### 5.1 Hyper-connections: `mix(x, w)` and `combine`

```text
xn      = gnorm_{w.norm}(x)                                [4][2560]
lo      = silu( down(xn) / 4 )                             [320]       (scale before the silu)
gate    = up(lo)                                           [4][2560]
cur     = ( sum_{s=0..3} xn_s * sigmoid(gate_s) ) / 4      [2560]      (block input; streams summed in order)
inj     = inject(xn) / 4                                   [4]         (absent on the output mixer)
combine: x_s += 2 * sigmoid(inj_s) * out                   for s = 0..3
```

The mixer's `cur` is the only input of a block's mixer or MoE: there is no other norm. Upstream
can fuse `[down | inject]` into one matrix (`hc_*_down_inject`); these files store them apart.

### 5.2 The n-gram embedding (block 1, before its mixer)

**Rows (host side).** For the token at position `p` with predecessors `t[p-1], t[p-2]`:

```text
ctx[0] = t[p]
for s in 1..3:  ctx[s] = (cut ? EOS : t[p-s]);  cut |= (p-s < 0) or t[p-s] == EOS      (EOS = 248044)
   i.e. a predecessor before the sequence start reads as EOS, and an EOS predecessor makes every
   older one EOS too; the token's own EOS does not cut.
mixed2 = ctx[0]*m[0] XOR ctx[1]*m[1]                    u64, wrapping multiplication
mixed3 = mixed2 XOR ctx[2]*m[2]
row[h] = mixed2 % size[h] + offset[h]    h = 0..7
row[h] = mixed3 % size[h] + offset[h]    h = 8..15
emb    = table[row[0]] | table[row[1]] | ... | table[row[15]]     16 x 160 = [2560]  (head h at h*160)
```

`m`, `size`, `offset` are the `ple.*` arrays of section 2 (m[0] multiplies the current token).
The predecessors come from the sequence's own tokens, so a sequence carries its last 2 tokens.
(Upstream reads them from the attention cells' `ext.tok`; an embedding input would hash the image
token 248056.) The 16 rows are 16 random 90-byte reads in a 28.8 GB file: they come from the page
cache (`llama_prefetch_rows` in upstream), never from a dequantised copy.

**Block.** `x` = the streams `[4][2560]` arriving at block 1:

```text
key    = gnorm_{ple_norm_key}( ple_key(emb) )                  [4][2560]
value  = ple_value(emb)                                        [2560]
q      = gnorm_{ple_norm_query}( x )                           [4][2560]
d_s    = <key_s, q_s> / sqrt(2560)
gate_s = sigmoid( sgn(d_s) * sqrt(max(|d_s|, 1e-6)) )          sgn(0) = 0
g_s    = value * gate_s                                        [4][2560]
c      = gnorm_{ple_norm_conv}( g )                            [10240]  conv input
conv[ch] = sum_{k=0..3} ple_conv1d[ch][k] * c_{p - (3-k)*3}[ch]    depthwise, dilation 3, causal
x_s   += g_s + silu(conv_s)
```

The conv reads `c` of positions `p, p-3, p-6, p-9`; positions before the sequence start read 0.
So the block carries the conv input `c` of the last 9 positions (`(kernel-1) * ngram_size`).

### 5.3 Gated delta net (36 blocks)

```text
qkv   = attn_qkv(cur)                                          [10240] = [q 16x128 | k 16x128 | v 48x128]
y     = silu( conv4(qkv) )      y[ch] = sum_{k=0..3} ssm_conv1d[ch][k] * qkv_{p-3+k}[ch]  (state: last 3 qkv)
q, k  = per head  x / sqrt(sum x^2 + 1e-6)                    (upstream build_gdn_l2_norm: eps inside the root)
beta  = sigmoid(ssm_beta(cur));   g = ssm_a * softplus(ssm_alpha(cur) + dt_bias)        [48]
per value head h = 0..47, key head hk = h % 16:
    S_h  = exp(g_h) S_h                                        S_h: [128 v][128 k], f32
    S_h += beta_h (v_h - S_h k_hk) k_hk^T
    o_h  = S_h q_hk / sqrt(128)
z     = attn_gate(cur)
out   = ssm_out( norm_{ssm_norm}(o_h) * sigmoid(z) )           per head norm over 128; sigmoid, not qwen35's silu
```

`h % 16` (tiled) is ggml's mapping (`iq1 = iv1 % neq1` in `gated_delta_net`); the HF code uses
`h / 3` (`repeat_interleave`), which means the converter reordered the value heads of
`attn_qkv` (v part), `attn_gate`, `ssm_*` and `ssm_out` (as it does for `qwen35`). Follow the GGUF:
`h % 16`. The update is ggml's order (decay, then delta with the decayed state, then readout with
the new state); the state layout is section 6.

### 5.4 Full attention with the indexer (12 blocks)

```text
qg       = attn_q(cur);  per head h: q_h = qg[h*512 .. h*512+256], gate_h = qg[h*512+256 .. h*512+512]
q_h      = rope_p( norm_{attn_q_norm}(q_h) )                   24 x 256
k_g      = rope_p( norm_{attn_k_norm}(attn_k(cur)_g) )         2 x 256  -> cache
v_g      = attn_v(cur)_g                                       2 x 256  -> cache
S        = positions selected by the indexer (below)
o_h      = sum_{j in S} softmax_j( <q_h, k_{h/12, j}> / 16 ) v_{h/12, j}
out      = attn_output( o * sigmoid(gate) )                    [6144] -> [2560]
```

**Indexer (QSA).** Positions are grouped in order into pools of `R = 4`: pool `j` = positions
`4j .. 4j+3`. With one sequence starting at 0, "in order" is by position; upstream groups the
cached cells of the sequence by rank (`indexer_kpool_by_order`), which is the same thing.

```text
raw_p      = indexer.k_proj(cur_p)                             [128], kept per position (not normed, not rotated)
pooled_j   = rope_{4j}( norm_{indexer.k_norm}( (raw_{4j} + raw_{4j+1} + raw_{4j+2} + raw_{4j+3}) / 4 ) )
             computed once, when position 4j+3 is cached, rotated to the pool's FIRST position
iq_h       = rope_p( norm_{indexer.q_norm}( indexer.q_proj(cur)_h ) )      h = 0..3, 128 each
visible    = pools j < (p+1)/4  (complete, ending at or before p)
tail       = positions p - ((p+1) % 4) + 1 ..= p   (0 to 3 positions of the incomplete pool)
score_j    = ( sum_h max(<iq_h, pooled_j>, 0) ) / sqrt(128)
selected   = the min(#visible, 512) visible pools with the highest score     (512 = top_k / R)
S          = { 4j .. 4j+3 : j selected } ∪ tail
```

* **Exact below the budget.** While `#visible <= 512`, i.e. `p <= 2050` (`(p+1)/4 <= 512`), every
  visible pool is selected and `S = 0..=p`: dense causal attention. The indexer changes nothing
  for the first 2,051 positions (and costs nothing but its keys).
* **Above** (`p >= 2051`), each query position chooses its own 512 pools (2,048 positions) plus
  its 0-3 tail positions. **The current position is not always attended**: when `(p+1) % 4 == 0`
  the token is the last member of a complete pool, which competes like any other.
* Ties: upstream's `ggml_top_k` is `std::partial_sort` on the CPU and its own kernel on CUDA; the
  order among equal scores is unspecified. The CPU reference keeps the lower pool index. Exact
  ties need two pools with bit-equal score sums; the likely case is several pools whose head dot
  products are all negative (score exactly 0) at the budget edge. `qsa::edge_margin` measures the
  gap at the edge (section 11).
* The pooled key of a pool never changes once made (a plain append); a sequence edit that drops
  positions drops the pools that are no longer complete.
* Upstream caches raw and pooled keys in an f16 cell row `[raw 128 | pooled 128]` (the pooled key
  of pool `j` sits in the row of its last member), and K/V in f16 (`-ctk/-ctv` default). The CPU
  reference keeps f32.

### 5.5 Mixture of experts

```text
p      = softmax( ffn_gate_inp(cur) )                          [512]
sel    = the 10 experts with the highest p (ties: lower id)
w_e    = p_e / max(sum_{sel} p, 6.1e-5)                        (no scale)
moe    = sum_{e in sel} w_e * down_e( silu(gate_e(cur)) * up_e(cur) )
shared = sigmoid( <ffn_gate_inp_shexp, cur> ) * down_sh( silu(gate_sh(cur)) * up_sh(cur) )
out    = moe + shared
```

## 6. State a sequence carries

| piece | where | per sequence (fixed) | per token (grows) |
|---|---|---|---|
| GDN recurrent state `S` | 36 blocks x 48 heads x 128 x 128, f32 | 36 x 3,145,728 B = **113.2 MB** | |
| GDN conv input (last 3 `qkv`) | 36 blocks x 10240 x 3, f32 | 36 x 122,880 B = **4.4 MB** | |
| PLE conv input `c` (last 9 positions) | block 1, 9 x 10240, f32 | **368,640 B** | |
| n-gram window | last 2 token ids | 8 B | |
| K and V | 12 blocks x 2 x (2 x 256) | | f16: 2,048 B per block, **24,576 B**; f32: 49,152 B |
| indexer raw keys | 12 blocks x 128 | | f16: 256 B per block, **3,072 B**; f32: 6,144 B |
| indexer pooled keys | 12 blocks x 128 per 4 positions | | f16: 64 B per block, **768 B**; f32: 1,536 B |

Totals: **118.0 MB fixed per sequence** (f32; it dominates up to ~4,000 tokens) plus **28.4 KB per
token** with f16 rows (56.8 KB in f32). At 32k tokens: 118 MB + 931 MB. Upstream's layout is the
same but stores `[raw | pooled]` as one 256-element f16 row per position: 30.7 KB per token.

Layout in the CPU reference (`qwen4/state.rs`): GDN `conv` `[channel][3]` oldest first and `s`
`[head][j = value][i = key]` (row `j` contiguous: `GdnArgs::state` of `decodrs-gpu`, ggml's
`s_out[j*S + i]`); K/V `[pos][kv_head][256]`; `idx_raw` `[pos][128]`; `idx_pooled` `[pool][128]`;
`ple_hist` `[9][10240]` oldest first; `recent` the last 2 tokens.

## 7. Truncation, snapshots and prefix sharing

* **Prefix-pure rows.** The K/V row, the raw indexer key and the pooled key of a pool depend only
  on the tokens up to that position (the pools are aligned to the sequence start, not to the
  cache). Two sequences with a common prefix have identical rows for it in every block, so the
  12 blocks' rows can be shared page by page exactly as in a plain attention model (a page of 256
  positions holds 64 whole pools; page boundaries never split a pool).
* **Not truncatable:** the 36 GDN states, their conv inputs and the PLE conv input. They summarise
  the whole prefix; a sequence can resume at position `c` only from a copy saved at `c`.
  **A checkpoint = GDN `S` + GDN conv + PLE conv input (118.0 MB) + `n_past` + the page table.**
  The n-gram window is not part of it (it is the last 2 tokens, which the token list has).
* **Truncating** to `c` (e.g. a rejected draft) = drop the rows `>= c`, drop the pooled keys of
  pools `j` with `4j + 3 >= c`, and restore the checkpoint at `c`. Pooled keys of complete pools
  below `c` stay valid.
* At 118 MB a checkpoint is too large to take at every page boundary (it would be 460 KB per
  token); take them where a fork is likely (end of the system prompt, end of each turn), and for
  draft verification keep the per-token GDN inputs of the draft window (the state before the
  draft plus `qkv`, `alpha`, `beta` of each drafted token: upstream's `rs_replay`) instead of
  copying 118 MB.
* **Selection is per query and not cacheable**: which pools a token attends to depends on its own
  query; nothing about the selection is stored.
* Snapshots in the CPU reference (`Qwen4Forward::snapshot`) clone the whole `Qwen4State`.

## 8. Operations a device version needs that `decodrs_gpu::Backend` / `InklingOps` do not have today

1. **Linears in the new formats**: Q2_0 (bulk of the weights: experts, some `attn_q`,
   `attn_qkv`, `attn_gate`, `ple_key`, shared experts), Q3_K, Q4_K (as a general linear, the
   backend has none), Q5_K, IQ4_XS, Q4_0, Q5_0, IQ4_NL, BF16 small linears (hc down/up/inject,
   router, indexer, `ssm_alpha/beta`, `ple_value`) — and for the coder IQ2_S, IQ3_XXS, IQ3_S
   experts. Today: PTQ1_0, Q6_K, Q8_0, NVFP4 and dense f32/f16/bf16.
2. **MoE with softmax routing** over 512 experts (top-10, renormalised) and a **sigmoid-gated
   shared expert**: `ink_router` is sigmoid + bias; the indexed expert matmul exists only for
   Q8_0/NVFP4 with `situ`; here gate and up are separate tensors and the activation is SwiGLU.
3. **Hyper-connection mixer and combine** (5.1): grouped RMS norm over 4 streams, rank-320
   down/up, sigmoid gate, stream mean, 4 inject weights, `x_s += 2 sigmoid(inj_s) out`. The
   residual is 4 x 2560 f32 = 40 KB per token (four times a plain model's).
4. **PLE block** (5.2): host-side hash and 16-row gather (rows uploaded as IQ4_NL bytes or f32),
   two projections, two grouped norms, per-stream gate with signed square root, a third grouped
   norm, a **dilated** (3) depthwise causal conv over 10240 channels with a 9-position state.
5. **Indexer**: per-position raw key projection, pool completion (mean of 4, RMS norm, RoPE at
   the pool's first position), 4-head ReLU scores over all visible pools, **per-query top-512 of
   up to n/4 pools**, then **attention over a gathered position list** (512 pools x 4 + tail);
   the existing attention kernels attend to a contiguous causal range.
6. **Attention**: head dim 256 with `n_rot = 64` RoPE base 1e7, GQA 12:1 (2 kv heads), per-head
   q/k RMS norms, sigmoid output gate from the interleaved half of `attn_q`. Close to `qwen35`'s,
   whose kernels may cover it with a different GQA ratio and the sparse key list.
7. **GDN**: `gdn_delta` matches (48 v / 16 k heads, 128, tiled `h % hk`) except the L2 norm's eps
   (inside the root here: `x / sqrt(sum + 1e-6)`; check the kernel) and the output gate
   (`sigmoid`, not `silu`: `sigmoid_mul` / `gated_fold` exist).
8. **Output head** = mixer + Q5_K (coder Q6_K) linear over 248320 rows; no final norm, no softcap.

## 9. Two cards

The weights do not fit one 24 GB card (general 35.0 GiB, coder 27.6 GiB of shard 1). Measured
per block: 0.71-0.74 GiB (general), 0.42-0.71 GiB (coder).

* **Split at block 24**: blocks 0-23 (+ `token_embd`) on card 0 = 17.40 GiB, blocks 24-47 (+ output
  head) on card 1 = 17.62 GiB (general). Coder: best at 25 (13.6 / 14.0 GiB); 24 gives 13.1 / 14.5.
  Each card then holds 6 full-attention blocks and 18 GDN blocks, so KV and recurrent state split
  evenly too: per sequence 59 MB fixed + 14.2 KB per token (f16 rows) on each card.
* **Hand-off**: one boundary, the 4-stream residual, 40 KB per token f32 (keep f32: the streams
  are summed into, bf16 would drift).
* **The n-gram lookup stays on the host**: hash on the CPU (16 multiplications and modulos per
  token), read 16 x 90 B rows from the mapped shard 2, upload 1,440 B per token (IQ4_NL as stored,
  dequantised on the device) or 10 KB f32 to card 0, which owns block 1. The table never goes to
  a GPU and never needs to be read whole; a prompt of `T` tokens touches at most `16 T` pages.
  The rows of the next token can be fetched while the current one runs (they depend only on token
  ids), and the window needs only the last 2 tokens.
* `token_embd` (0.25 GiB) can live on the host the same way (one row per token) to give card 0
  some room; the output head (0.41 GiB) belongs on card 1 with the last blocks.

## 10. Python reading (HF transformers `qwen4_exp`, vLLM `qwen4_exp`): agreements and differences

Agree with llama.cpp: hash (int64 wrapping multiply, XOR, non-negative remainder, m[0] on the
current token, heads 0-7 bigram and 8-15 trigram, EOS fill at the start and across an EOS), PLE
gate with signed square root and `1e-6` clamp, dilated conv (kernel 4, dilation 3, tap 3 =
current), `g + silu(conv)` added to every stream before the attention mixer; mixer
`silu(down/hc)`, sigmoid gate, stream mean, `2 sigmoid(inject/hc)` combine, final mixer with no
norm; indexer: pooling = mean, then norm, then RoPE at the block's first token, ReLU-sum / sqrt(d)
score, budget in tokens / ratio, only the incomplete tail always kept, no sink; per-head
interleaved `[q | gate]`; MoE softmax, top-10, renormalised, sigmoid-gated shared expert; GDN
l2 norm `x * rsqrt(sum + 1e-6)`, `-exp(A_log) * softplus(a + dt_bias)`, sigmoid output gate.

Differences (none affects text with these files):
* GDN head mapping: HF `h / 3`, ggml `h % 16` — a converter reordering (see 5.3).
* Norm weights: HF `(1 + w)`; the GGUF stores the folded value.
* Image tokens: HF hashes the placeholder ids, llama.cpp hashes `ple.image_token_id` for embedding
  inputs.
* Ties in top-k (experts, pools): both unspecified.

## 11. Verification of the CPU reference

Tests (real-model ones skipped unless `DECODRS_QWEN4_MODEL` / `DECODRS_QWEN4_CODER_MODEL` point at
the first shard; run them with `--release -- --test-threads=1`):

* **Gate (a), dequantisers.** `decodrs-gguf/tests/dequant_gguf_py.rs`: every new decoder (Q2_0,
  Q4_0, Q5_0, IQ4_NL, Q3_K, Q5_K, IQ4_XS, IQ2_S, IQ3_XXS, IQ3_S) bit-equal to gguf-py on random
  blocks (`tools/dequant_random_fixture.py`). `decodrs-model/tests/qwen4_dequant.rs`: rows decoded
  by the forward pass's own decoder (`Mat`) equal gguf-py on real tensors, one tensor of every type
  in each build (13 types each, both shards: start rows, rows inside the last expert, two slices of
  the n-gram table at head offsets): sums and sums of squares to 1e-6 relative, extrema and 256
  sampled values exactly (`tools/qwen4_dequant_fixture.py`). Both builds pass.
* **State.** `qwen4_state.rs`: a 103-token prompt with an EOS inside, evaluated in one call and as
  61 + 1 + 41, gives bit-identical logits (GDN states, conv inputs, PLE conv input and window,
  K/V, raw and pooled indexer keys all carried); caches hold 103 rows and 25 pools; the fixed state
  is 118,038,528 B (+ 8 B of window); `Forward::snapshot` / `restore` reproduce the logits bit for bit.
* **Gates (b), (c).** `qwen4_reference.rs` against the GPU llama-server fixtures (`-ngl 99 -fa on`,
  f16 cache). The CPU reference rounds K, V and the indexer keys to f16 as it caches them, as the
  reference does (`Qwen4State::f16_cache`; `DECODRS_QWEN4_F32_CACHE=1` runs the f32
  specification). This matters on repeated text: on `p3000_repeat` the f32 cache moves the tail
  token 248044 by 1.4 (mean 0.65), the f16 cache brings the mean to 0.17 — the indexer's selection
  there is within 2e-6 of a tie (below).

**The reference is noisy; the tolerances are its own noise.** llama.cpp's CPU backend
(`-ngl 0 --device none`, f16 cache; fixture `ggml_cpu_next_token_top20.json`) against its GPU
oracle, and this reference against the oracle (head = reference top-20 tokens with logprob > -6,
max |d|; mean over those > -10):

| prompt | tokens | llama.cpp CPU vs GPU | this, f16 cache | this, f32 cache |
|---|---|---|---|---|
| `p1_one_token` | 1 | 0.301 / 0.089 | 0.116 / 0.040 | 0.116 / 0.040 |
| `p10_english` | 10 | 0.133 / 0.098 | 0.017 / 0.100 | 0.017 / 0.100 |
| `p100_prose` | 100 | 0 / 0 | 0 / 0 | 0 / 0 |
| `p100_code` | 100 | 0.698 / 0.253 | 0.498 / 0.216 | 0.398 / 0.175 |
| `p700_prose` | 700 | 0.386 / 0.180 | 0.377 / 0.178 | 0.316 / 0.148 |
| `p700_chat` | 749 | 0.000 / 0.187 | 0.000 / 0.056 | 0.000 / 0.061 |
| `p700_repeat` | 700 | 0.454 / 0.196 | 0.379 / 0.413 | 0.384 / 0.235 |
| `p1500_code` | 1,500 | 0.445 / 0.138 | 0.550 / 0.183 | 0.189 / 0.106 |
| `p3000_prose` | 3,000 | 0.669 / 0.459 | 0.172 / 0.277 | 0.137 / 0.272 |
| `p3000_code` | 3,000 | 0.000 / 0.317 | 0.000 / 0.223 | 0.000 / 0.144 |
| `p3000_repeat` | 3,000 | 0.000 / 0.236 | 0.000 / 0.170 | 0.001 / **0.649** |
| `p5000_prose`, `p10000_prose` | 5,000, 10,000 | 0.662 / 0.169, 0.624 / 0.164 | not run (ignored tests, 10-25 min) | |
| coder `p100_code` | 100 | 0.794 / 0.722 | 1.259 / 0.651 (0.899 / 0.432 from the CPU backend) | |
| coder `p700_chat` | 749 | 0.152 / 0.177 | 0.041 / 0.053 | |
| coder `p3000_prose` | 3,000 | 0.306 / 0.272 | 0.318 / 0.401 | |

The argmax equals the oracle's on every prompt. Limits: general head 0.8, mean 0.5 (the CPU
backend reaches 0.70 / 0.46); coder head 1.3, mean 0.8 (coder `p100_code`: the three
implementations are 0.4-0.9 apart pairwise; a layer-by-layer comparison with
`llama-eval-callback -ngl 0` on 41 tokens, `examples/qwen4_trace`, shows the hidden-state sums
agreeing to 0.3 % after block 0 and drifting to a few % by block 46, no step anywhere).

Greedy (teacher-forced on the oracle's 300 tokens; a step may differ only where the oracle's top-2
gap is below 0.5, coder 0.8, and at most at half of those steps):

| prompt | steps differing | oracle near-ties | largest oracle gap where we differ |
|---|---|---|---|
| `p10_english` | 1 of 6 | 1 | 0.11 |
| `p100_code` | 7 of 300 | 41 | 0.36 |
| `p700_chat` | 1 of 300 | 37 | 0.06 |
| `p3000_chat` (prompt and continuation past 2,048 keys) | 6 of 300 | 77 | 0.19 |
| coder `p100_code` | 18 of 300 | 77 | 0.63 |

On coder `p100_code` llama.cpp's own CPU backend, teacher-forced on the same continuation, picks
our token (not the oracle's) at steps 69 and 75, and shrinks the oracle's 0.63 gap at step 96 to 0.44.

**Indexer edge.** On the 3,000-token prompts the selection runs on 11,388 (block, position) pairs
each. The gap between the last pool in and the best pool out was exactly 0 once on `p3000_prose`
and once on `p3000_repeat` (f16 cache), and otherwise at least 1.2e-6 — ties exist but are rare;
their order is unspecified upstream (5.4).

**Bug sensitivity** (each planted alone, then reverted; general build):

| planted bug | `p10_english` next | `p100_code` next | `p700_prose` next | `p10_english` greedy |
|---|---|---|---|---|
| n-gram hash: multipliers of slots 0 and 1 swapped | fails, mean 0.70 | fails, head 3.74 | fails, head 2.15 | fails at step 5 (no near-tie) |
| GQA: query head `h` reads kv head `h % 2` instead of `h / 12` | fails, mean 1.55 | fails, head 8.38, argmax | fails, head 4.78, argmax | fails at step 1 (our gap 0.92) |
| PLE conv taps reversed | fails, mean 0.57 | fails, head 6.33 | fails, head 2.41, argmax | fails at step 5 (our gap 1.16) |

The indexer, checked on `p3000_prose` (11,387 selections):
* selecting the **worst** 512 pools instead of the best: fails (head 3.22, mean 1.82) — the gate
  does see the selection;
* a pool made visible one position late (`n_vis = p/4` instead of `(p+1)/4`, its positions moved
  to the always-kept tail): **passes** (head 0.04, mean 0.23); the unit tests
  `qwen4::qsa::tests` fail on it;
* the pooled key rotated to the pool's last position instead of its first: **passes** (head 0.18,
  mean 0.24). With base 1e7 only the fastest of the 32 rotary pairs turn noticeably over 3
  positions; the pool scores move by ~0.02-0.25, inside the 0.03-0.35 by which our scores
  already differ from `llama-eval-callback`'s (below). This detail rests on reading the two
  reference implementations, which agree (first member).

**Indexer scores against `llama-eval-callback -ngl 0`** (general build, the 3,069-token `long`
text of `tokens.json`, ubatch 512 = our chunk, f16 cache; `examples/qwen4_trace --rows
indexer_score5`): the visible-pool pattern (-inf columns) is identical, and the printed scores
agree to ~0.5 % in block 3 (e.g. last token: 10.302 / 5.501 / 6.957 / 8.009 / 9.447 against
10.324 / 5.491 / 6.979 / 8.009 / 9.451) and to ~4 % in block 47.

Not run: the 5,000- and 10,000-token prompts on this reference (CPU time; the tests exist,
`#[ignore]`d), the coder's `p10000_prose`, and anything with images.
