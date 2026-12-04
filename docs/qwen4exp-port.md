# Qwen3.8-Flash-Next (`qwen4exp`) on decodrs: the device pass

The specification is `docs/qwen4exp-architecture.md`; this document is about the many-sequence
device forward pass, how it was checked, and what it measures.

## What runs where

* **Ops** (`crates/decodrs-gpu/src/q4/`): the trait `Qwen4Ops` with argument structs that state
  each op's per-row semantics; `cpu_q4/` is the definition of correct, `nv/` the PTX kernels,
  `nv2/ops_q4.rs` forwards each op to the card that holds its parameters or cache pool. Seven
  model ops (`q4_mix` with the combine folded in, `q4_router`, `q4_ple`, `q4_gdn`,
  `q4_attn_prep`, `q4_select`, `q4_attention`), the small BF16 linears and the quantized
  linears of every format of both builds.
* **Pass** (`crates/decodrs-model/src/qwen4/batch/`): `Qwen4Batch<B: Qwen4Ops>`. A pass is a
  list of rows (sequence, position, token); a row's result does not depend on the other rows.
  The blocks are split into two parts at block 24, one per card; `token_embd` and the 28.8 GB
  n-gram table stay on the host (table advised `MADV_RANDOM`, rows read in parallel per (row,
  head)). The residual hand-off between the cards is the 4-stream residual of the pass's rows.
* **Memory** (`batch/layout.rs`): one pool of 3.47 MiB units per card; unit `u` exists on both
  cards. A page = 256 positions of the card's 6 attention blocks (K/V, raw and pooled indexer
  keys), shared between sequences by prefix. A state slot = 18 units per card (GDN states and
  conv histories, n-gram conv history): 124 MiB per live sequence or checkpoint, the cost of the
  pages of 4,608 positions, hence chunk checkpoints every 8,192 positions on this model.
* **Serving**: `decodrs-server -m <first shard> -np N -c C` selects the model by architecture
  (`decodrs-server/src/sched_q4.rs`), one replica over both cards through the scheduler
  (`decodrs_sched::Q4Batch`); chat format from the template.

## Correctness

Tests (`crates/decodrs-model/tests/`):

* `qwen4_batch.rs`, tiny random model with every feature on (indexer budget exceeded from
  position 19, n-gram EOS cuts, stacked and split gate/up, most formats, the kernels' head
  shapes): on the CPU backend the pass equals the CPU reference to 1e-5; rows are bitwise
  independent of the pass and of how a sequence is cut into passes; forks equal sequences
  alone. The same on `nv` and `nv2` (`DECODRS_Q4_BACKEND`), where logits are within 5e-2 of
  the reference (the int8 activations of the quantized linears; unchanged with the attention,
  GDN or glue ops forced back to their CPU definitions).
* `qwen4_batch_real.rs`, the real file against the oracle fixtures (general build, nv2):
  next-token top-20 on all 17 prompts up to 10,049 tokens, every argmax equal; worst head
  |d| 0.79 (p5000_prose), worst mean 0.47 (p3000_repeat), limits 0.8 / 0.5 (the reference's
  own CPU-vs-GPU band). Greedy, teacher-forced, 300 steps: every difference at an oracle near-tie
  (p100_code 10 of 41 near-ties, p700_chat 4 of 37, p100_prose 5 of 44, p3000_chat 8 of 77,
  p700_repeat 0, p10_english 0; largest oracle gap at a differing step 0.42), and the measured
  knife edge (below) now agrees with the oracle. These are the figures of the two-part f16 mixer
  definition (2026-12-04, with the shared-expert fusion); the f32 mixer gave 0.69 / 0.48 and
  9 / 3 / 4 / 6. The fixtures together, one row each
  per pass, give logits bit-identical to each alone at every step. Logit fingerprints are
  printed per prompt and are the acceptance test for kernel changes that claim unchanged bits.
  Fingerprints of that definition (general build, nv2, budget 2000 MiB, 2026-12-04): p1_one_token
  `ebf9cd590d8fab8c`, p10_english `06c825a198d001c7`, p100_code `2ef5bfb3c568085b`, p100_prose
  `5f30cbaf58f7ac70`, p700_chat_think_off `a81b8e129a773b31`, p700_prose `6c663c20dd525cce`,
  p700_repeat `1f9d414927295ba0`, p700_chat `465b455975162f89`, p1500_code `d512214eb25647a0`,
  p1500_prose `16a54b133a259ab7`, p3000_code `d59ad54f25cfb590`, p3000_prose `fc036114135318f8`,
  p3000_repeat `12392c1f7867ae87`, p3000_chat `8c52ce998088f7c2`, p5000_prose `7c5763adc73de18a`,
  p10000_prose `e200d7de19f71a7e`, p10000_chat `bac727c5df1d082d`.
  Coder build (IQ1_M, nv2, budget 2000 MiB, 2026-12-04, three agreeing runs): p100_code
  `279b2e8ff57f5786`, p700_chat `18ca1f6dfa0d13c5`, p3000_prose `cf95a37dd39173d8`, p10000_prose
  `201c805f589ee6e6`.
  The gates compare each run's fingerprints with the recorded sets
  (`tests/fixtures/qwen4exp/fingerprints_general.json`, `fingerprints_coder.json`,
  `tests/fixtures/qwen4_35b/fingerprints.json`; `tests/common/q4_fingerprints.rs`): a difference
  prints `FINGERPRINT MISMATCH` with both values and fails the test when
  `DECODRS_Q4_STRICT_FINGERPRINTS=1` (set it in regression runs; a kernel change that moves bits
  updates the fixture deliberately). This is what catches a silently corrupted run: on 2026-12-04
  a coder run passed 5/5 with four wrong fingerprints (head |d| off by up to 0.07, two more greedy
  differences), and two reruns of the same binary reproduced the recorded bits.
* Resident-weight check, `DECODRS_VERIFY_RESIDENT=1` (`decodrs-gpu/src/resident.rs`): every weight
  a verified upload put on a card is summed in 4 KiB blocks at upload, and
  `Backend::verify_resident` downloads all of them again and reports each changed block (card,
  weight name, offset; for a single flipped bit the byte at upload and now). The real-file gates
  call it after every gate (about 12 s per 28 GiB). The cards have no ECC and the upload check
  cannot see a change that happens afterwards.
* `tests/common/mixed.rs` (test-only backend): runs an op on its CPU definition on host copies
  of its buffers (`DECODRS_Q4_CPU_OPS`), or checks a device op against the CPU definition on
  identical inputs (`DECODRS_Q4_CHECK_OPS`).

### Sparse attention in decode is the most rounding-sensitive part of this model

Past 2,050 positions each query position chooses its own 512 pools by score; near the budget
edge two pools can be within 1e-6, and which one wins changes the attended positions. On the
greedy fixture `p3000_chat` (prompt 3,049 tokens) step 31 the oracle prefers token 1328 by
0.894 and the device pass prefers 31084 by 0.321, deterministically. Measured:

| run (34 teacher-forced steps) | step 31 |
|---|---|
| every op on the device (4 runs, one with a sync after every attention call) | 31084 (differs) |
| attention on its CPU definition | 1328 (agrees) |
| n-gram block on its CPU definition (block 1 only, ~1e-6 from the device) | 1328 (agrees) |
| router on its CPU definition | 1328 (agrees) |
| select on its CPU definition | 31084 (differs) |
| attention prep on its CPU definition | 31084 (differs) |
| q4_attention vs its CPU definition on identical inputs, every call | max \|d\| 1.6e-5 |
| llama.cpp CPU backend (`-ngl 0`) vs its own GPU oracle | 1328 by 0.131 (oracle: 0.894) |

A 1e-6 change in block 1 flips the outcome, and the reference's own two backends are 0.76 apart
in that gap: the path crosses a discrete near-tie of the model's state (an indexer pool at the
budget edge or an expert at a routing tie). It is not a wrong op. The gate keeps "differences
only at oracle near-ties" and lists this step in `KNIFE_EDGES` with the evidence;
`knife_edge_p3000_chat` re-measures it (with the router on its CPU definition the step must agree
with the oracle).

## Host side

`token_embd` rows and the n-gram table rows are read from the mapped shards for every row of
every pass, so their page-cache state is part of the speed. Measured (`examples/q4_host_bench.rs`):
a token's 16 table rows cost 4.8 us warm; cold, with the kernel's default readahead, 4.1 ms one
token at a time (readahead pulled 6.7 GB for 4,000 tokens), 0.94 ms with `MADV_RANDOM`, and tens
of ms under other processes' I/O. Both shards (35 + 27 GB) do not fit 62 GB of RAM: with shard 1
still cached after the upload the table was evicted and a `-np 1` server decoded a 2,069-token
prompt at 1.8 tok/s. So after the upload the pass unmaps shard 1 and drops it from the page cache,
reads `token_embd` back, and reads the whole table in on a background thread (10-33 s);
`DECODRS_Q4_WARM_TABLE=0` leaves the page cache alone. This is done by this model's loader only
(`qwen4/batch/host.rs`, called from `Qwen4Batch::new`); the other models' loaders and the
shared `GgufFile` behaviour are unchanged (`GgufFile` only gained the explicit `advise`,
`prefetch` and `release_pages` calls).

## Benchmarks against the reference

llama-server renders the chat template's default system message for the reasoning effort
("Reasoning effort is set to xhigh ...") when a request gives none; decodrs-server passes its own
`--reasoning-effort` (default `medium`, which renders no system message: prompts 42 tokens
shorter). Every benchmark against the reference runs decodrs-server with
`--reasoning-effort default` (the template's default, xhigh): `bench_openai.py compare` then
reports the reference's prompt token counts (128 / 2,111 / 8,255) and the 128-token run's output
identical to llama.cpp's. `tools/qwen4_device_gates.sh` does this for both of its servers.

## Performance

See `/data/cache/bonsai/q-dev-logs/timing.md` for the measurements per change. At the time of
writing, single stream through the server (`-np 1`, reference prompts, quiet cards): prefill
1,362 / 2,730 / 1,875 tok/s and decode 94.5 / 91.6 / 92.7 tok/s at 128 / 2,111 / 8,255 prompt
tokens, against llama.cpp's 531 / 1,751 / 1,983 and 77.8 / 75.7 / 73.5; 8 sequences decode at
389 tok/s summed (`q4_bench`); agentbench on the reference trace 34.3-37.2 s against llama.cpp's
68.2 s, with no second-run penalty (the scheduler's staleness-before-class eviction).

## Not done here

The coder build's device gates, the two earlier models' GPU suites after these merges, drafting
(none for this model), images.
