# Qwen4-35B-A3B: what the accuracy gates can and cannot say

Measured 2026-12-04 on `Qwen4-35B-A3B-UD-IQ4_XS`, device pass at 0a33e60 (one RTX 3090, every op on
the device). Reference: llama.cpp 8c447d5 (the build that made the CUDA fixtures), its CPU backend
run as `-ngl 0 --device none`. Fixtures and commands: `/data/cache/bonsai/qwen4-35b-ref/fixtures`
(`ggml_cpu_next_token_top20.json`, `ggml_cpu_greedy_forced_top5.json`,
`ggml_cpu_modes_p100_prose.json`) and `tools/fx_cpu_backend.sh`, `fx_cpu_modes.sh`,
`fx_cpu_modes2.sh`. Logs: `/data/cache/bonsai/q-dev-logs/s6`. No limit was changed on the strength
of this page by its author; the two rules at the end were adopted by the owner afterwards.

**Summary.** This model, at this quantisation, turns differences below 1e-4 into 10-40 % by its
last block. llama.cpp shows it against itself: the same tokens give logprobs 0.3-1.0 apart
depending on how they are split into batches. Our device and our CPU definition sit inside or at
the edge of that spread. The CUDA fixture is one sample of it, not a ground truth to 0.5.

## 1. Three implementations against the CUDA fixture

Head / mean |d| of the next-token logprobs over the fixture's top-20 (head: reference logprob above
-6; mean: above -10), argmax in brackets. The llama.cpp CPU column uses only the tokens present in
both top-20 lists; ours use the whole logit row. "CPU definition" is the `Qwen4Model` reference
path with the cache rounded to f16 (`measure_all_prompts` in `tests/qwen4_35b_reference.rs`).

| prompt | CUDA argmax | llama.cpp CPU | our device | our CPU definition |
|---|---|---|---|---|
| p1_one_token | 2614 | 0.181 / 0.079 (2614) | 0.072 / 0.027 (2614) | 0.115 / 0.037 (2614) |
| p10_english | 314 | 0.005 / 0.348 (314) | 0.001 / 0.298 (314) | 0.002 / 0.262 (314) |
| p100_prose | 15 | 0.000 / 0.000 (15) | 0.000 / 0.000 (15) | 0.000 / 0.000 (15) |
| p100_code | 1752 | 0.830 / 0.308 (1752) | **1.114** / 0.314 (1752) | 0.902 / 0.304 (220) |
| p700_prose | 1436 | 0.736 / 0.280 (424) | 0.573 / 0.191 (424) | 0.655 / 0.232 (424) |
| p700_repeat | 279 | 0.000 / 0.000 (279) | 0.000 / 0.000 (279) | 0.000 / 0.000 (279) |
| p700_chat_think_off | 550 | 0.243 / 0.347 (550) | 0.052 / 0.263 (550) | 0.171 / 0.263 (550) |
| p700_chat | 760 | 0.002 / 0.461 (760) | 0.002 / **0.583** (760) | 0.001 / 0.449 (760) |
| p1500_prose | 1354 | **2.855 / 1.424** (1354) | 0.864 / **0.534** (1354) | 0.364 / 0.294 (1354) |
| p1500_code | 198 | 0.837 / 0.344 (198) | 0.328 / 0.171 (198) | 0.326 / 0.168 (198) |
| p3000_prose | 2972 | 0.000 / 0.205 (2972) | 0.001 / 0.131 (2972) | 0.002 / 0.472 (2972) |
| p3000_code | 333 | 0.001 / **0.664** (333) | 0.001 / 0.254 (333) | 0.001 / 0.285 (333) |
| p3000_repeat | 8556 | 0.000 / 0.218 (8556) | 0.000 / 0.080 (8556) | 0.000 / 0.186 (8556) |
| p3000_chat | 760 | 0.001 / 0.433 (760) | 0.001 / 0.215 (760) | 0.004 / **0.565** (760) |
| p5000_prose | 3091 | 0.521 / 0.202 (3091) | 0.709 / 0.208 (14107) | 0.916 / 0.255 (21780) |
| p10000_prose | 279 | 0.371 / 0.357 (279) | 0.446 / 0.201 (279) | 0.278 / 0.272 (279) |
| p10000_chat | 760 | 0.435 / **0.501** (760) | 0.787 / 0.464 (760) | **1.446 / 1.011** (760) |

Bold: over the current limits (head 1.0, mean 0.5, set from the six prompts up to 720 tokens). The
reference's own two backends exceed them on three prompts, the device on three, the CPU definition
on two, and never on the same prompt as each other except p10000_chat's mean. Device gate result
on the merged head: 14 of 17 pass, fingerprints unchanged by the shared-expert fusion.

## 2. llama.cpp's answer depends on the batch partition

p100_prose plus the oracle's first k greedy tokens, llama.cpp CPU, top-2 at the last position. The
first part is evaluated in one request and the rest with `cache_prompt`. Both builds (8c447d5 and
the newer CPU-only one) agree to three decimals in every row.

| evaluation | step 1 (101 tokens) | step 3 (103 tokens) | step 5 (105 tokens) |
|---|---|---|---|
| one batch | 220 -1.014, 11 -1.303 | 18 -1.228, 16 -1.313 | 14944 -0.311, 18295 -1.629 |
| split after token 1 | 11 -1.115, 220 -1.155 | 18 -1.287, 16 -1.371 | 14944 -0.350, 18295 -1.418 |
| split after token 50 | 220 -1.296, 11 -1.312 | 16 -1.403, 18 -1.493 | 14944 -0.384, 18295 -1.285 |
| last 3 tokens separate | 11 -1.174, 220 -1.363 | 16 -1.116, 18 -1.565 | 14944 -0.301, 18295 -1.506 |
| last token alone | 11 -0.963, 21631 -1.551 | 16 -0.944, 18 -1.654 | 14944 -0.777, 18295 -0.867 |
| one token per step from the prompt on | 11 -0.963, 21631 -1.551 | 16 -0.985, 18 -1.755 | 18295 -0.643, 14944 -0.867 |
| CUDA fixture (generated incrementally) | 11 -1.206, 21631 -1.312 | 16 -0.983, 18 -1.912 | 14944 -0.278, 18295 -1.542 |
| ours, device (decode row = chunk row, bit for bit) | 21631 -1.053, 11 -1.255 | 18 -1.031, 16 -1.428 | not measured |
| ours, CPU definition (`Qwen4Batch` on the CPU backend) | 21631 -1.097, 11 -1.225 | 18 -1.099, 16 -1.454 | not measured |

The difference is full size at step 1 and does not grow with the step. `-ctk f32 -ctv f32` changes
no digit (whether this architecture's cache honours the flag was not checked).

Flash-Next (general Q2_0, its own p100_prose fixture, same script, llama.cpp 8c447d5 CPU;
`/data/cache/bonsai/qwen38-ref/fx_cpu_modes2.out`) shows the same dependence at about a third of
the size and without an argmax change at these steps:

| evaluation | step 1 | step 3 | step 5 |
|---|---|---|---|
| one batch | 11 -0.607, 220 -1.759 | 18 -1.180, 16 -1.545 | 18295 -0.212, 5213 -1.778 |
| split after token 50 | 11 -0.571, 220 -1.733 | 18 -1.091, 16 -1.615 | 18295 -0.189, 5213 -1.956 |
| last token alone | 11 -0.700, 220 -1.504 | 18 -1.071, 16 -1.607 | 18295 -0.199, 5213 -1.853 |
| one token per step | 11 -0.700, 220 -1.504 | 18 -1.167, 16 -1.558 | 18295 -0.196, 5213 -1.877 |
| CUDA fixture | 11 -0.673, 220 -1.468 | 18 -1.132, 16 -1.552 | 18295 -0.204, 5213 -1.836 |

Its spread is 0.03-0.26 logprob over the partitions tried, against 0.3-1.0 on the 35B, which is
why Flash-Next's greedy gates hold against incrementally generated fixtures and the 35B's do not.

## 3. Where it starts: below 1e-4, then roughly tenfold per block

`llama-eval-callback` dumps of one 150-token prompt as one ubatch and as three ubatches of 50, last
token's row, 4 printed decimals (`s6/evalcb100-ub512.log`, `evalcb100-ub50.log`, `evalcb_cmp.py`):

* blocks 0 and 1: no printed difference in any tensor, including the GDN state and the conv history
  read back from the cache (both f32 in the dump). An f16-stored recurrent state would show at
  1e-3 in block 0; it does not.
* block 2: 1e-4 in the GDN's gated norm, 0.3 % after its `ssm_out` product, 1-2 % at block 3's mixer.
* 3-5 % by blocks 7-9, 10-15 % by blocks 14-19, 24-46 % in blocks 34-39 (relative rms over the six
  printed elements of the attention mixer's output: coarse).

A 4-token prompt as one batch and as four one-token ubatches shows no difference anywhere. In the
source the GDN op is a plain per-token recurrence with no chunked variant and no single-token
branch; the only token-count-dependent path found is the rollback replay (`rs_replay_keep`), not
tested separately.

## 4. Our device against our CPU definition

`tests/qwen4_35b_trace.rs` (`s6/a3b-trace.log`): p100_prose and three teacher-forced decode steps
on the device, on the device with the mixers as their CPU definition (exact f32 projections, `mix_q`
of the `Mixed` test backend), and on `Qwen4Batch` over the CPU backend.

| | device | device + exact f32 mixers |
|---|---|---|
| block 0 mixer output, prompt rows | 1.42 % | 0 |
| block 6 / 15 / 20 / 39 mixer output | 5.6 / 9.1 / 15.3 / 10.3 % | 4.9 / 8.8 / 15.1 / 11.1 % |
| logits, prompt | 6.9 % | 5.1 % |
| logits, decode steps 1 / 2 / 3 | 15.1 / 14.8 / 12.3 % | 8.1 / 10.2 / 33.0 % |

The same growth as llama.cpp's against itself, so the drift is the model's conditioning acting on
the first per-product difference, not one wrong kernel; exact mixers remove only the first blocks'
share. The 33 % at step 3 starts where block 2's routed expert ids differ from the CPU run's: a
discrete flip on a single row.

## 5. Cache rounding at 10,000 tokens

`Qwen4Model` reference path, cached K, V and indexer keys rounded to f16 as stored against kept in
f32 (`DECODRS_Q4_MEASURE_ONLY`, `DECODRS_Q4_MEASURE_F32_CACHE`):

| prompt | f16 cache | f32 cache |
|---|---|---|
| p10000_chat | 1.446 / 1.011 | 0.607 / 0.550 |
| p10000_prose | 0.278 / 0.272 | 0.382 / 0.275 |

A 5e-4 relative change moves the chat prompt by 0.84 / 0.46 and the prose prompt by 0.10 / 0.00.
On p10000_chat the device and llama.cpp's CPU backend also leave the CUDA fixture in the same
direction on most tokens (token 7: +0.43 / +0.44; 11280: -0.86 / -1.47; 40: +0.79 / +0.91).

## 6. Sparse-attention pool selection at 10,000 tokens

p10000_chat, last position (2,505 pools visible, 512 selected per attention block). Reference
path with f16 and with f32 cache (`tests/qwen4_35b_pools.rs`, `s6/pools-cpu.log`) and the device
(`DECODRS_Q4_SEL_DUMP` of the `Mixed` test backend, `s6/pools-device.txt`). Pools of the 512 that
differ, and the margin at the budget edge (last pool in minus best pool out; scores reach 10-13.6):

| block | f16 vs f32 reference | device vs f16 ref | device vs f32 ref | edge margin f16 / f32 | largest score change f16 -> f32 |
|---|---|---|---|---|---|
| 3 | 0 | 8 | 8 | 2.3e-4 / 2.0e-4 | 0.002 |
| 7 | 1 | 8 | 9 | 5.0e-5 / 1.3e-3 | 0.066 |
| 11 | 0 | 10 | 10 | 5.9e-3 / 5.4e-3 | 0.33 |
| 15 | 3 | 11 | 12 | 1.2e-3 / 3.5e-3 | 0.34 |
| 19 | 17 | 35 | 25 | 1.5e-3 / 3.8e-5 | 0.76 |
| 23 | 16 | 31 | 24 | 3.3e-4 / 1.0e-3 | 0.74 |
| 27 | 22 | 35 | 26 | 4.7e-4 / 2.1e-4 | 1.35 |
| 31 | 27 | 38 | 27 | 3.1e-3 / 2.2e-3 | 2.21 |
| 35 | 42 | 73 | 65 | 1.3e-3 / 1.6e-4 | 2.24 |
| 39 | 59 | 78 | 56 | 2.0e-3 / 9.9e-4 | 2.79 |

The edge margin is 1e-5 to 1e-3 of the score range in every block and both runs: with 2,505
scores ranked, the 512th and 513th are always close, so some pool flips under any rounding-level
change. The first flip between the two reference runs is one pool at block 7 (margin 5e-5); from
block 19 on the scores themselves have moved by 0.7-2.8 and the selections differ in 3-12 % of
the pools. The device matches neither run: 8 pools differ already at the first sparse block, where
the two reference runs still agree, because its block inputs are already a few percent away. The
flips and the drift feed each other; which one produces the 1.446 / 1.011 was not separated.
Nothing inside the definition makes the choice robust: a tie rule only orders exact ties, and
these are near-ties. Robustness would need a changed definition (for example a score band at the
edge inside which both pools are kept), which no reference implements.

## 7. Greedy steps

Teacher-forced on the CUDA oracle's tokens, llama.cpp's CPU backend (one token per step) picks a
different token from CUDA at 6 of 217 steps on p10_english, 34 of 300 on p100_prose, 18 of 300 on
p100_code, 9 of 300 on p700_chat, 0 of 300 on p700_repeat and 13 of 300 on p3000_chat.

The device's differences up to where `greedy_a3b` stops (p100_prose step 3):

| fixture, step | CUDA gap | ours | llama.cpp CPU, one token per step | under rule 2 |
|---|---|---|---|---|
| p10_english 1 | 0.243 | 9564 | 17163 -1.673, 9564 -1.811 | near-tie |
| p10_english 20 | 0.287 | 357 | 357 | CPU backend's argmax |
| p10_english 34 | 0.157 | 15 | 20 -1.076, 21 -1.743, 15 -1.858 | near-tie |
| p10_english 42 | 0.167 | 668 | 668 | CPU backend's argmax |
| p10_english 57 | 0.037 | 3668 | 3668 | CPU backend's argmax |
| p10_english 189 | 0.120 | 5821 | 5821 | CPU backend's argmax |
| p100_prose 1 | 0.106 | 21631 | 11 -0.963, 21631 -1.551 | near-tie |
| p100_prose 3 | 0.929 | 18 | 16 -0.985, 18 -1.755 | accepted only because llama.cpp picks 18 when the 103 tokens are one batch, or split after token 1 |

Steps after p100_prose 3 and the other four fixtures are not classified: the device run stops at
the first failure.

## 8. Not known

* The origin of llama.cpp's partition dependence below 1e-4 (float summation order depending on
  the batch shape is a guess; not verified).
* Which evaluation corresponds to the model as trained. Nothing in llama.cpp's source states it,
  and the model's own reference code was not consulted.
* Which of our ops contributes most to the device's first per-block difference once the mixers are
  exact (attention, GDN and the expert products were not isolated), and how many routed experts
  flip per block.
* `Qwen4Batch` on the CPU backend beyond a few hundred tokens (about 10 minutes per 100 tokens).

## 9. Adopted rules (owner's decision, 2026-12-04)

Both rules apply to the Qwen4-35B-A3B device gates only (`a3b_` fixtures of
`tests/qwen4_batch_real.rs`; code in `tests/common/q4_a3b.rs`). Every other model's limits are
unchanged.

**Rule 1, next-token.** A prompt passes if `head <= max(1.0, 1.5 x ref_head)` and
`mean <= max(0.5, 1.5 x ref_mean)`, where `ref_*` is llama.cpp's own CPU backend against its CUDA
fixture on the same prompt, computed by the test from
`tests/fixtures/qwen4_35b/ggml_cpu_next_token_top20.json` (over the tokens both top-20 lists
hold). The argmax condition is as before. The factor is `A3B_REF_FACTOR`. Head / mean:

| prompt | device | reference's own | limit applied | passes by |
|---|---|---|---|---|
| p1_one_token | 0.072 / 0.027 | 0.181 / 0.079 | 1.000 / 0.500 | fixed limit |
| p10_english | 0.001 / 0.298 | 0.005 / 0.348 | 1.000 / 0.523 | fixed limit |
| p100_prose | 0.000 / 0.000 | 0.000 / 0.000 | 1.000 / 0.500 | fixed limit |
| p100_code | 1.114 / 0.314 | 0.830 / 0.308 | 1.245 / 0.500 | reference spread (head) |
| p700_prose | 0.573 / 0.191 | 0.736 / 0.280 | 1.104 / 0.500 | fixed limit |
| p700_repeat | 0.000 / 0.000 | 0.000 / 0.000 | 1.000 / 0.500 | fixed limit |
| p700_chat_think_off | 0.052 / 0.263 | 0.243 / 0.347 | 1.000 / 0.521 | fixed limit |
| p700_chat | 0.002 / 0.583 | 0.002 / 0.461 | 1.000 / 0.692 | reference spread (mean) |
| p1500_prose | 0.864 / 0.534 | 2.855 / 1.424 | 4.283 / 2.136 | reference spread (mean) |
| p1500_code | 0.328 / 0.171 | 0.837 / 0.344 | 1.255 / 0.516 | fixed limit |
| p3000_prose | 0.001 / 0.131 | 0.000 / 0.205 | 1.000 / 0.500 | fixed limit |
| p3000_code | 0.001 / 0.254 | 0.001 / 0.664 | 1.000 / 0.996 | fixed limit |
| p3000_repeat | 0.000 / 0.080 | 0.000 / 0.218 | 1.000 / 0.500 | fixed limit |
| p3000_chat | 0.001 / 0.215 | 0.001 / 0.433 | 1.000 / 0.649 | fixed limit |
| p5000_prose | 0.709 / 0.208 | 0.521 / 0.202 | 1.000 / 0.500 | fixed limit |
| p10000_prose | 0.446 / 0.201 | 0.371 / 0.357 | 1.000 / 0.536 | fixed limit |
| p10000_chat | 0.787 / 0.464 | 0.435 / 0.501 | 1.000 / 0.751 | fixed limit |

The rule is loose where the reference is loose: on p1500_prose it would accept 4.28 / 2.14.

**Rule 2, greedy.** A step where our token differs from the CUDA oracle's is accepted if the
near-tie rule of every model holds (oracle top-2 gap below 0.5 and our gap below the head limit),
or if our token is llama.cpp's argmax at that step under one of its evaluations of the same
teacher-forced tokens: its CPU backend one token per step (`ggml_cpu_greedy_forced_top5.json`) or
its CPU backend with the position re-prefilled as the last row of one batch
(`ggml_cpu_greedy_one_batch.json`, generated only for the steps the first two do not accept).
Anything else fails. The share limit on near-tie differences is unchanged.

Result on the device (2026-12-04, one card, `greedy_a3b`; the six fixtures alone and together are
bit-identical over every step):

| fixture | steps | differ | near-tie | CPU one token per step | CPU one batch | unaccepted |
|---|---|---|---|---|---|---|
| p10_english | 217 | 6 | 6 | 0 | 0 | 0 |
| p100_prose | 300 | 22 | 15 | 3 | 1 (step 3) | 3 |
| p100_code | 300 | 11 | 11 | 0 | 0 | 0 |
| p700_chat | 300 | 7 | 6 | 1 | 0 | 0 |
| p700_repeat | 300 | 0 | 0 | 0 | 0 | 0 |
| p3000_chat | 300 | 11 | 9 | 2 | 0 | 0 |

**The greedy gate does not pass.** Three steps of p100_prose are accepted by no branch; at each of
them the device itself is within 0.13 of a tie between its token and the oracle's, and the CUDA
gap is just over the 0.5 near-tie limit:

| step | ours (our gap over the oracle's token) | CUDA (top-2 gap) | llama.cpp CPU, one token per step | llama.cpp CPU, one batch |
|---|---|---|---|---|
| 10 | 496 (0.022) | 220 (0.565) | 343 -1.939, 220 -1.958, 90448 -2.075 | 220 -1.718, 52965 -2.315, 90448 -2.356 |
| 83 | 50 (0.122) | 33 (0.681) | 33 -0.341, 85 -2.072, 50 -2.361 | 33 -0.652, 85 -1.179, 50 -3.130 |
| 298 | 5224 (0.011) | 3421 (0.581) | 3421 -1.943, 78241 -2.542, 2124 -2.748 | 3421 -1.917, 2124 -2.643, 78241 -2.656 |

Further batchings of the same tokens on llama.cpp's CPU backend (split after token 1, after token
50, last three tokens separate, last token alone) do not pick our token at any of the three steps
either. Logprob of the two tokens in question, llama.cpp's range over its seven evaluations (CUDA,
one token per step, one batch, the four splits) and the device
(`tests/qwen4_35b_steps.rs`, `s7/steps-device.log`, `s7/steps-llama-splits.out`):

| step | oracle's token: llama.cpp range, device | our token: llama.cpp range, device |
|---|---|---|
| 10 | 220: -1.54 to -1.96, -1.83 | 496: -2.25 or lower (in the top-5 of two evaluations only), -1.80 |
| 83 | 33: -0.10 to -0.65, -0.91 | 50: -1.28 to -3.13, -0.79 |
| 298 | 3421: -1.67 to -2.02, -2.36 | 5224: -2.56 to -2.92, -2.35 |

At step 83 the reference moves its own second token by 1.85 between evaluations, and the device
is 0.49 above the highest of them; at steps 10 and 298 the device is 0.2-0.5 outside the range
on one or both tokens, with four tokens within 0.2 of each other in its own distribution at
step 298.

Nothing was widened for them.
