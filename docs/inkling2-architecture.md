# Inkling-2 (`inkling2_loop`): the per-token computation, its state, and how it fits the cache

This is the specification the device forward pass is to be built from. It was transcribed from
upstream llama.cpp (`/data/cache/bonsai/ref/llama.cpp-up`: `src/models/inkling2.cpp`,
`src/models/inkling2-loop.cpp`, `src/llama-graph.cpp` `build_moe_ffn` / `build_attn_mha` /
`build_inp_mem_hybrid_iswa_rel`, `src/llama-kv-cache.cpp` `set_input_relative_pos`,
`ggml/src/ggml-cpu/ops.cpp`), checked against the vLLM implementation
(`vllm/models/inkling2/nvidia/`), and implemented in plain f32 in
`crates/decodrs-model/src/inkling/` (the CPU reference, `InklingModel`). Section 9 says how the CPU
reference was verified against the reference server.

File: `Inkling-2-Mini-UD-Q4_K_XL.gguf`, `general.architecture = inkling2_loop`.

## 1. Notation

* `T` tokens per call at positions `p = n_past .. n_past + T` (absolute, from 0; no BOS is added by the model).
* Activations are token-major `[T][width]` (the memory layout of a ggml tensor `[width, T]`).
* A weight with GGUF dims `[n_in, n_out]` is `n_out` rows of `n_in`: `W(x)[r] = sum_i W[r][i] x[i]`.
  Expert tensors `[n_in, n_out, n_expert]` are `n_expert` such matrices, expert `e` = rows
  `e*n_out .. (e+1)*n_out`. **No projection has a bias.**
* `norm_w(x)` = RMS norm with weight `w`, eps = `f_norm_rms_eps` (1e-6, inside the sqrt):
  `x / sqrt(mean(x^2) + eps) * w`.
* `rms(x)` = the same without a weight. Inside `mix` and `control` the eps is a hard-coded `1e-6`.
* `clip_t(x)` per head: `x / max(||x||_2, t) * t` (shrinks to L2 norm `t`, never grows).
* `softcap_c(x) = c * tanh(x / c)`, `sigmoid(x) = 1 / (1 + e^-x)`.

## 2. Hyper-parameters (this file)

| name | value | GGUF key (`inkling2_loop.`…) |
|---|---|---|
| `n_vocab` / padded | 200058 / 201024 | `vocab_size_unpadded` / `vocab_size` |
| `n_embd` | 2304 | `embedding_length` |
| `n_layer` (physical) | 24 | `block_count` |
| `n_head` / `n_head_kv` / `head_dim` | 24 / 8 / 128 | `attention.head_count(_kv)`, `key_length` (= `value_length`) |
| GQA | query head `h` reads kv head `h / 3` | |
| `f_norm_rms_eps` | 1e-6 (9.9999997e-7) | `attention.layer_norm_rms_epsilon` |
| `qk_clip` | 22.627417 (16 sqrt 2) | `attention.qk_clip` |
| `n_relative` / `relative_extent` / `relative_clip` | 16 / 1024 / 8.0 | `attention.relative_*` |
| `log_scale_floor` / `log_scale_alpha` | 8192 / 0.1 | `attention.log_scale_*` |
| `n_swa` | 1024 | `attention.sliding_window` |
| sliding layers | all but 5, 11, 17, 23 | `attention.sliding_window_pattern` |
| `n_conv` | 4 | `shortconv.l_cache` |
| attention-residual block | 6 layers | `attn_res.block_size` |
| experts | 128, 8 used, hidden 1152 | `expert_count`, `expert_used_count`, `expert_feed_forward_length` |
| `situ_beta` / `situ_linear_beta` | 4.0 / 25.0 | `activation.situ_*` |
| `expert_weights_scale` | 8.0 | `expert_weights_scale` |
| final logit soft-cap | 30.0 | `final_logit_softcapping` |
| loop | core = layers `[6, 18)`, 3 passes, controller rank 64 | `loop.start`, `loop.end`, `loop.count`, `loop.gate_rank` (`loop.varying = false`) |
| RoPE | none (`rope.dimension_count = 0`); positions enter only through the relative bias and `tau` | |

## 3. Tensors

Per physical layer `il` (`blk.il.`), dims in GGUF order, type in this file:

| tensor | dims | type | use |
|---|---|---|---|
| `attn_norm` | [2304] | F32 | sliding layers: the one attention input norm |
| `attn_q_inp_norm`, `attn_k_inp_norm`, `attn_v_inp_norm` | [2304] | F32 | full layers: q / k / v input norms |
| `attn_q`, `attn_gate` | [2304, 3072] | Q8_0 | q; output gate |
| `attn_k`, `attn_v` | [2304, 1024] | Q8_0 | k, v (before their conv) |
| `attn_output` | [3072, 2304] | Q8_0 | |
| `attn_rel` | [2304, 384] | Q8_0 | relative-position query `[24][16]` |
| `attn_sink_proj` | [2304, 24] | BF16 | one sink logit per head |
| `attn_q_clip` | [128, 24] | F32 | per-channel scale before the q clip (element `h*128 + c`) |
| `attn_rel_clip` | [16, 24] | F32 | per-channel scale before the r clip |
| `attn_rel_bias` | [16, 1024] | F32 | bias direction of distance `d` = elements `d*16 .. d*16+16` |
| `attn_k_conv`, `attn_v_conv` | [4, 1024] | F32 | static taps, channel `c` tap `k` = element `c*4 + k`, tap 3 = current token |
| `attn_k_conv_proj`, `attn_v_conv_proj` | [2304, 32] | BF16 | full layers only: dynamic taps, row `head*4 + lag` |
| `attn_post_conv`, `ffn_post_conv` | [4, 2304] | F32 | static taps on the attention and FFN outputs |
| `attn_res_query` | [2304] or [2304, 3] | F32 | depth queries; 1 on sliding, 3 (q, k, v) on full layers; absent on layer 0 |
| `ffn_res_query` | [2304] | F32 | |
| `ffn_norm` | [2304] | F32 | |
| `ffn_gate_inp` | [2304, 128] | F32 | router |
| `exp_probs_b.bias` | [128] | F32 | selection bias (selection only) |
| `ffn_gate_up_exps` | [2304, 2304, 128] | NVFP4 (layers 0-19), Q8_0 (20-23) | rows `0..1152` gate, `1152..2304` up |
| `ffn_down_exps` | [1152, 2304, 128] | NVFP4 / Q8_0 | |
| `ffn_gate_up_exps.scale`, `ffn_down_exps.scale` | [128] | F32 | NVFP4 layers only: per-expert output scale (~1e-4; the NVFP4 values are ~400) |

Loop tensors, core layers 6..17 only: `loop_msg_query` [2304, 4] (columns q, k, v, ffn), and for
`c` in `q, k, v, ffn`: `loop_c_ctrl_down` [4608, 64], `loop_c_ctrl_gain` [64, 2304],
`loop_c_ctrl_forget` [64, 2304], all F32.

Model level: `token_embd` [2304, 201024] Q8_0, `token_embd_norm` [2304], `output` [2304, 201024]
Q8_0, `output_norm` [2304], `output_res_query` [2304].

NVFP4 (ggml type 40) is 36-byte blocks of 64 weights: 4 UE4M3 scale bytes (one per 16), then 32
bytes of E2M1 nibbles; `crates/decodrs-gguf/src/nvfp4.rs`. A weight's real value is
`nvfp4 * scale[e]` where `scale` is the `.scale` tensor; ggml applies it to the matmul output.

## 4. Layer visits and cache slots

The 24 physical layers are run as 48 **visits**, each with its own key/value cache and conv
state (a "cache slot"; upstream expands `n_layer` to 48 and shares the weights):

```text
prelude  layers 0..5               slots 0..5
pass 0   layers 6..17              slots 6..17
pass 1   layers 6..17              slots 24..35      (slot = 24 + (pass-1)*12 + (il-6))
pass 2   layers 6..17              slots 36..47
coda     layers 18..23             slots 18..23
```

Full-attention slots: 5, 11, 17, 23, 29, 35, 41, 47 (8). The other 40 are sliding.

## 5. The forward pass

```text
x      = norm_{token_embd_norm}(token_embd[tok])               [T][2304]
blocks = []                                                     completed residual blocks
cur    = x
for il in 0..6:            cur = layer(il, slot il, cur, blocks)
prelude, prelude_blocks = cur, blocks                           (blocks = [x] here)
for pass in 0..3:
    if pass > 0:
        bank     = blocks[len(prelude_blocks) + 1 ..]           the previous pass's block 6..11
        bank_out = cur                                          the previous pass's output
        cur, blocks = prelude, prelude_blocks
    for il in 6..18:
        msg = pass > 0 ? mix(bank, bank_out, loop_msg_query[il]) : none     [T][4][2304]
        cur = layer(il, slot(il, pass), cur, blocks, msg)
for il in 18..24:          cur = layer(il, slot il, cur, blocks)
h      = norm_{output_norm}( mix(blocks, cur, output_res_query) )
logits = softcap_30( output(h) )[0 .. 200058]
```

### 5.1 `mix(blocks, cur, query)`: attention over depth

`query` is `[n_q][2304]`. For each token, states `s = [rms(b) for b in blocks] + [rms(cur)]`
(eps 1e-6, no weight); for each query `q`:
`w = softmax_i(<q, s_i> / sqrt(2304))`, `out_q = sum_i w_i s_i`. The **normalised** states are
mixed. Result `[T][n_q][2304]`. (The order of states does not matter; upstream lists blocks newest
first, then `cur`.)

### 5.2 `control(cur, msg, ctrl)`: loop controller (passes 1 and 2 only)

```text
g      = ctrl_down( [rms(cur); rms(msg)] )        [4608] -> [64]
out    = (cur - tanh(ctrl_forget(g)) * cur) + tanh(ctrl_gain(g)) * msg
```

### 5.3 `layer(il, slot, cur, blocks, msg)`

```text
inpSA = cur
# attention inputs
if il == 0:   in_q = in_k = in_v = cur
else:         m = mix(blocks, cur, attn_res_query)
              sliding: in_q = in_k = in_v = m[0];   full: in_q, in_k, in_v = m[0], m[1], m[2]
if msg:       in_j = control(in_j, msg[j], ctrl[j])      for j = q, k, v
sliding:      in_j = norm_{attn_norm}(in_j)              (one norm, applied to each)
full:         in_j = norm_{attn_j_inp_norm}(in_j)
a = attention(in_q, in_k, in_v)                           section 5.4

if il % 6 == 0:  blocks.append(inpSA);  cur = a           a new residual block starts
else:            cur = inpSA + a
ffn_inp = cur
h = mix(blocks, cur, ffn_res_query)[0]
if msg:          h = control(h, msg[ffn], ctrl[ffn])
h = norm_{ffn_norm}(h)
f = conv(moe(h), ffn_post_conv)                           sections 5.5, 5.6
return ffn_inp + f
```

Note `il % 6` uses the physical layer, so layers 0, 6, 12, 18 start blocks; with the loop the
blocks of a pass > 0 are rebuilt from the prelude's.

### 5.4 Attention

```text
q  = attn_q(in_q)                       [24][128]
k  = conv(attn_k(in_k), attn_k_conv, dyn = full ? attn_k_conv_proj(in_k) : none)     [8][128]
v  = conv(attn_v(in_v), attn_v_conv, dyn = full ? attn_v_conv_proj(in_v) : none)     [8][128]
r  = attn_rel(in_q)                     [24][16]
q  = clip_22.63(q * attn_q_clip)        per head
k  = clip_22.63(k)                      per head
v  = rms(v), eps f_norm_rms_eps         per head, no weight
r  = clip_8(r * attn_rel_clip)          per head
full layers only:  tau(p) = 1 + 0.1 * ln(max(1, (p + 1) / 8192));   q *= tau, r *= tau
sink = attn_sink_proj(in_q)             [24]
append k, v to the slot's cache
for each head h (kv head g = h / 3), visible keys j:
    bias(d) = <r_h, attn_rel_bias[d]> - sink_h    for d = p - pos_j < 1024,   -sink_h beyond
    s_j     = <q_h, k_j[g]> / sqrt(128) + bias(p - pos_j)
    o_h     = sum_j exp(s_j) v_j[g] / (1 + sum_j exp(s_j))          (a zero "sink" logit)
visible: full layers pos_j <= p;  sliding layers 0 <= p - pos_j < 1024 (the current token included)
o  = o * sigmoid(attn_gate(in_q))       [3072]
a  = conv(attn_output(o), attn_post_conv)
```

The relative extent equals the window on sliding layers, so there every visible key has a learned
bias. On full layers keys more than 1023 back get bias `-sink` only. K is stored after its conv and
clip and carries no position: `tau` scales only q and r (it depends on the query position).

### 5.5 Short convolution `conv(x, w, dyn)`

Per channel `c` with the previous 3 raw inputs kept in the slot's state:

```text
s[t] = sum_{k=0..3} w[c][k] * x[t-3+k]                         (tap 3 = current token)
     + sum_{lag=0..3} dyn[t][head(c)][lag] * x[t-lag]          (dynamic taps: full-layer K and V)
y[t] = (x[t] + s[t]) / sqrt(5)          static
     = (x[t] + s[t]) / 3                with dynamic taps
```

`head(c) = c / 128`; `dyn` row index `head*4 + lag`. Inputs before position 0 are zero.

### 5.6 Mixture of experts

```text
p    = sigmoid(ffn_gate_inp(h))                [128], f32
sel  = top 8 of (p + exp_probs_b)
w_e  = p_e / (sum_{sel} p + 1e-20) * 8.0
gu   = ffn_gate_up_exps[e](h) * gate_up_scale[e]        gate = gu[0..1152], up = gu[1152..2304]
act  = 4 tanh(gate/4) sigmoid(gate) * 25 tanh(up/25)
moe  = sum_{e in sel} w_e * ffn_down_exps[e](act) * down_scale[e]
```

No shared expert. (`*_scale` = 1 on the Q8_0 expert layers 20-23.)

## 6. State a sequence carries

| piece | per slot | slots | length | size |
|---|---|---|---|---|
| keys and values | K, V rows of `8 x 128` each | 8 full-attention | unbounded (all positions) | 4 KB/token/slot in f16, **32 KB per token** |
| keys and values | same | 40 sliding | the last 1023 positions (the next token sees distances 0..1023, itself included) | at most 160 MB per sequence in f16, regardless of length |
| conv history | last 3 raw inputs of K (1024), V (1024), attention output (2304), FFN output (2304) = 6656 channels | all 48 | 3 positions | 80 KB per slot in f32, **3.8 MB per sequence** |

Nothing else is carried between tokens: the attention residuals (`blocks`), the loop bank and the
messages mix states of the **same** token only, and `tau` is a function of the position.

In the CPU reference this is `InklingState` (`inkling/state.rs`): per slot `k`, `v`, `first`
(position of the first cached row; sliding slots drop older rows after every `eval`) and `conv`
(`[6656][3]`, channel-major, oldest first: llama.cpp's recurrent-state row layout). Upstream
stores it the same way: a hybrid memory with an ISWA key/value cache (base: full layers, swa:
sliding layers, both per slot) and a recurrent cache of `n_embd_r = 3 * 6656` floats per slot.

## 7. Truncation, snapshots and prefix sharing

* **Key/value rows are prefix-pure.** The K and V row of position `p` in any slot depend only on
  tokens `0..p` (causal, no RoPE, no position offset, `tau` does not touch K). Two sequences with
  a common prefix have identical rows for it, in every slot: they can be shared page by page,
  exactly as for a plain attention model.
* **The conv history is the only thing that cannot be rewound.** It holds the last 3 raw
  projections, which are not in the key/value cache (that holds post-conv rows). So a sequence can
  resume at position `c` only from a saved conv state at `c` — the same rule as `qwen35`'s
  recurrent state, but the state is 3.8 MB (f32) instead of 156.9 MB. A checkpoint = conv state +
  `n_past` + page table. At that price it is reasonable to checkpoint at **every page boundary**
  (256 positions: 15 KB per token, under half the 32 KB/token of the full-attention rows), which
  makes forking possible at any page boundary, as for a pure attention model.
* **Sliding slots** need only the last 1023 rows. A live sequence may release its sliding-slot
  pages older than `n_past - 1023`; a checkpoint at position `c` pins the sliding rows
  `c-1023 .. c` (at most 5 pages of 256) plus every full-attention row before `c`. If pages hold
  all 48 slots together, the sliding part of old pages is dead weight; keep two page pools (8
  full-attention slots: 256 x 8 x 4 KB = 8.4 MB per page; 40 sliding slots: 41.9 MB per page) so
  old sliding pages can be freed while the full-attention pages stay shared.
* **Truncating to an arbitrary position** (e.g. rejecting a drafted token) = keep the rows up to
  that position (both kinds) + restore the conv state saved at it. A device version that verifies
  drafts should save the conv state before the draft (3.8 MB copy) or keep per-token conv inputs
  for the draft window only.
* **Snapshots in the CPU reference** (`InklingForward::snapshot`) clone the whole `InklingState`:
  the full-attention rows, the retained sliding rows and the conv state. `restore` replaces the
  state; the snapshot stays valid. That is the reference behaviour, not a design for the device.

## 8. Operations a device version needs that `decodrs_gpu::Backend` does not have today

1. **Q8_0 linear** (weights of every attention matrix, the embedding and `output`, experts of
   layers 20-23); today there are PTQ1_0 and Q6_K linears only.
2. **NVFP4 linear with a per-expert output scale**, as an indexed **MoE matmul** (8 of 128 experts
   per token, `mul_mat_id`-style, gate/up fused) — no MoE op exists.
3. **Router**: f32 dense linear (2304 x 128) + sigmoid + biased top-8 + normalise x 8.
4. **`situ` activation** on the split gate/up halves (two `tanh`, one sigmoid).
5. **BF16 / F32 small linears** (sink projection 24 rows, conv-tap projections 32 rows, loop
   controllers 4608 -> 64 -> 2304).
6. **Short conv with residual and scale**, static and with per-head dynamic taps, over 6656 conv
   channels per slot (`conv_silu` exists but applies silu and has no residual, scale or dynamic taps).
7. **Per-head L2 clip with per-channel pre-scale** (q, k, r), **un-weighted per-head RMS norm** (v),
   per-token `tau` scaling.
8. **Attention with a relative-position bias and a per-query sink**: bias `<r_h, rel_bias[d]> -
   sink_h` gathered by distance (`attn_rel_bias` 16 x 1024 per layer, beyond 1024 only `-sink`),
   no RoPE, sliding window 1024 on 40 of 48 slots, GQA 3:1, head dim 128. Existing attention
   kernels assume RoPE'd q/k, head dim 256 and no bias.
9. **Depth attention `mix`**: RMS-normalise up to ~5 states, dot with 1-4 queries, softmax,
   weighted sum; and the **controller** `control`.
10. **Soft-capped logits** (`30 tanh(x/30)`) and a padded vocabulary (201024 rows, 200058 used).
11. A cache layout with 48 slots of two kinds (section 7) and conv-state snapshots.

## 9. Verification of the CPU reference

Tests (all skipped unless `DECODRS_INKLING_MODEL` points at the GGUF):

* `tests/inkling_dequant.rs` (gate a): Q8_0, NVFP4 and BF16 rows decoded by the forward pass's own
  row decoder equal llama.cpp gguf-py's dequantisation exactly (sums, extrema and 256 sampled
  values per case; 12 cases incl. NVFP4 experts 0, 1, 64, 127, Q8_0 experts, rows past the
  unpadded vocabulary). Reference numbers: `tools/inkling_dequant_fixture.py`.
* `tests/inkling_state.rs`: a 1,100-token prompt evaluated in one call and as 700 + 1 + 299 + 100
  gives bit-identical logits; sliding slots hold exactly 1,023 rows and full slots 1,100 afterwards;
  `Forward::snapshot` / `restore` at 700 reproduces the same logits bit for bit.
* `tests/inkling_reference.rs` (gates b, c): against the oracle llama-server (GPU, `-fa on`, f16
  cache), fixtures in `tests/fixtures/inkling2/reference.json`.

**The reference is noisy, and in this model the noise is large.** In tensor dumps
(`llama-eval-callback -ngl 0` vs `examples/inkling_trace --ggml-cpu`, which rounds activations to
Q8_0 like ggml's CPU backend) layer 0's q, k, v and r agree to 2e-5 and its attention output to
2e-4, but from there the 8-bit activation rounding of the reference flips the 8th of 128 experts
on near-tied tokens (seen directly in the `ffn_moe_topk` dumps of layers 6, 11 and 12) and the
hidden states drift to 5-15 % by the coda. llama.cpp's own CPU backend therefore disagrees with its
GPU oracle by tenths of a logprob; that is the floor any implementation can reach, and the
tolerances are set from it:

| prompt | tokens | llama.cpp CPU vs GPU: head max / mean | this CPU reference vs GPU: head max / mean |
|---|---|---|---|
| `p1_one_token` | 1 | 0.024 / 0.009 | 0.038 / 0.012 |
| `p10_english` | 10 | 0.168 / 0.109 | 0.115 / 0.052 |
| `p100_prose` | 100 | 0.406 / 0.090 | 0.256 / 0.066 |
| `p100_code` | 100 | 0.105 / 0.069 | 0.567 / 0.479 |
| `p700_prose` | 700 | 0.067 / 0.076 | 0.206 / 0.122 |
| `p1500_prose` | 1,500 | 0.344 / 0.103 | 0.177 / 0.074 |
| `p5000_prose` | 5,000 | 0.611 / 0.321 | 0.343 / 0.140 |
| `p10000_prose` | 10,000 | 0.366 / 0.190, **argmax differs** (oracle top-2 gap 0.02) | 0.469 / 0.141 |
| `p700_chat`, `p1500_code`, `p10000_chat` | 711, 1,500, 10,011 | 0 / 0 | 0 / 0 |

Head = reference top-20 tokens with logprob > -6; mean over those > -10 (below that the backends
differ by whole units: 1.4 mean on `p10000_chat`). On the last row the top token has logprob
~0 and every other is below -10, so there is nothing to compare. Argmax equals the oracle's on
every prompt. Limits: head 0.8, mean 0.6, argmax equal unless the oracle's top-2 gap is under 0.5.

`p100_code` is the one prompt where we are further from the oracle than llama.cpp's CPU backend
is: our tail tokens (-5.6 .. -8.9) sit 0.5-0.8 lower. With the CPU backend's rounding emulated
(`inkling_eval --ggml-cpu`) they move 0.3-0.5 towards the oracle (-5.82 / -7.94 / -8.10 / -9.11
against -5.63 / -7.63 / -7.82 / -8.88), which points to amplified rounding rather than different
arithmetic; it is not a proof.

Greedy (gate c), teacher-forced over the oracle's 300-token continuations (`gen`), 1,500 steps on
5 prompts (10 to 10,011 tokens): 39 steps pick a different token, every one at a near-tie (the
oracle's own top-2 gap at most 0.31, our gap between the two tokens at most 0.60); at most 11 of 300
per prompt. Free-running greedy decoding first parts from the oracle at step 9-49.

**Resolving power.** Deliberate bugs make the gate fail by far: swapped controller gain/forget,
reversed dynamic-conv lags, reversed relative-bias distances, a sign error on the sink, GQA head
mapping `h % 8` instead of `h / 3` all give head errors of 2 to 19 on 10-100-token prompts. Two
hardly stand out from the noise: rotating the q/k/v message columns (0.2-0.5, would pass) and
putting the prelude block in the loop bank (up to 1.2, fails one prompt of three). Those two rest
on reading upstream and vLLM, which agree, and on upstream's converter
(`conversion/inkling2.py`: message queries are stacked `[q[2i], kv[2i], kv[2i+1], q[2i+1]]` =
q, k, v, ffn; it also de-interleaves vLLM's gate/up rows into halves and flips the static conv taps
so that tap 3 is the current token).

**Where upstream and vLLM differ** (none changes the math for this file): vLLM keeps the residual
blocks, the conv output, the mixed inputs and q/r before `tau` in bf16 and quantises MoE
activations to NVFP4/MXFP8; upstream is f32 with 8-bit activations. vLLM's clip is
`x * min(t / (||x|| + 1e-6), 1)` against upstream's `x / max(||x||, t) * t`. vLLM normalises the
routing weights without the `1e-20`. vLLM's code defaults (`log_scale_floor` 128000, 384 experts,
softcaps off, interleaved gate/up columns) are overridden by the checkpoint config / converter; the
GGUF values (8192, 128, betas 4 / 25, gate rows first) are what the oracle runs and what this
implementation uses.

**Checking a device version.** End to end, a correct device pass will sit as far from the oracle
and from this CPU reference as the table shows, so end-to-end logprobs cannot catch small bugs.
Check it per layer visit instead: give the device layer the CPU reference's input for that visit
(the `l_out` of the previous slot, from `eval_traced`) and the same conv history, and compare that
layer's outputs. Within one layer the only discontinuity is expert selection; compare with the
CPU's expert ids forced, or skip tokens whose 8th and 9th biased scores are within 1e-3.

**Speed of the CPU reference** (Ryzen 9 5950X, 32 threads): prefill about 9 tokens/s (1,100
tokens in 116 s, 10,000 in 19 min), decode 0.36 s per token on a short context and 0.64 s at
10,000. Weights stay packed in the mmap and rows are decoded on use (nothing is dequantised up
front, resident memory is the 16.4 GB of mapped file); a state is 411 MB at 1,100 tokens (f32).
