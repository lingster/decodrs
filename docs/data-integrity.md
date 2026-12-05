# Data integrity on cards and a host without ECC

The dual-3090 host has no ECC on the cards, and the models are larger than its page cache. A
weight that is wrong in memory makes every answer of that process wrong while every gate still
passes. This page says what checks exist, what each can and cannot see, what was observed, and
what is proposed. Status 2026-12-04.

## What exists

| check | switch | what it compares | sees | does not see |
|---|---|---|---|---|
| Verified upload (`decodrs-gpu/src/verify.rs`) | on unless `DECODRS_VERIFY_UPLOAD=0` | each weight on the device, read back right after its upload, with the host bytes it was uploaded from | a transfer that arrives wrong (repaired by re-upload, counted in the "weights uploaded" line) | anything after the check; host bytes that were already wrong when read |
| Resident check (`decodrs-gpu/src/resident.rs`) | `DECODRS_VERIFY_RESIDENT=1` | every verified weight, downloaded again, with its 4 KiB block sums taken at upload | a device weight that changed after upload: card, tensor, offset; for one flipped bit the byte at upload and now | host bytes wrong at upload (the sums are of the same bytes); device buffers that are not weights; host-side data |
| Recorded fingerprints (`tests/common/q4_fingerprints.rs`) | warns always, fails with `DECODRS_Q4_STRICT_FINGERPRINTS=1` | the logit bits after each gate prompt with a tracked fixture per build | any cause that changes the result, at no cost | where the cause is; anything outside the gate prompts |

Cost of the resident check: 24 bytes of host memory per 4 KiB of weights (about 0.6 %) and one
download of all weights per call: 8-9 s for the 35B (19.85 GiB, one card), 11-12 s for the coder
build (28.38 GiB), 14-16 s for the general build (34.91 GiB). The real-file gates call it after
every gate when the switch is on, which doubles the general run (285 s to 568 s).
`Backend::verify_resident` is a trait method; the server does not call it yet.

## What was observed

* 2026-12-04 19:46, coder gates on both cards (merge/qwen4 e70bc4e): 5/5 passed, but all four
  logit fingerprints differed from the run of 17:30 on the same code, head |d| was off by up to
  0.07 and greedy p100_code differed at 16 steps instead of 14. The run was wrong from its first
  prompt to its last and consistent within the process (fixtures alone and together
  bit-identical). The upload reported no wrong chunk. Two reruns of the same command at 19:51 and
  19:53 reproduced the 17:30 bits exactly. Same command line, environment and memory layout in
  all four logs. The process was gone before anything could be read back, so neither the card nor
  the tensor is known.
* Earlier, separately: a rare single-bit change in resident data was seen on the second card
  (noted in the project's working notes; not re-examined here).
* After the resident check and the fingerprint record were added: 19 coder runs (95 re-reads),
  one general run (19) and one 35B run (17), about 3,700 GiB read back, no changed block and no
  fingerprint mismatch. An hour is too short to say anything about an event seen twice in a day.

The 19:46 shape (wrong from the start, self-consistent, gone in the next process) is what a
weight wrong at load looks like. Two places can produce it and only one is covered now:

1. a device weight altered after its upload check: covered by the resident check;
2. a page of the GGUF wrong in host memory when it was read: the wrong bytes are uploaded
   faithfully, pass the upload check and are summed by the resident check. Nothing sees this
   today except the fingerprints, which cannot say where. That day the host's page cache was
   being turned over by mappings of 35 + 27 GB on 62 GB of RAM.

Which of the two it was is not known.

## Host-side verification (implemented 2026-12-05)

Built in `crates/decodrs-gguf/src/integrity.rs` (sidecar builder/verifier + `O_DIRECT` mismatch
diagnosis) and CLI `crates/decodrs-gguf/examples/gguf_sums.rs` (`gguf_sums build|verify <shard>`),
wired into `GgufFile`, `Mat::row_bytes_of`, and `qwen4/batch/upload.rs` under `DECODRS_VERIFY_HOST=1`.
Original design notes below:

Check file bytes against a sidecar of block sums at the moment they are used.

1. **Sidecar.** `<shard>.sums` per GGUF shard: the three sums of `resident.rs` per 4 KiB block
   of the file, with the file's size, mtime and whole-file SHA-256. Built by one sequential read;
   the SHA-256 is compared with the published hash of the download, or the sidecar is built twice
   with the page cache dropped in between and must agree.
2. **Rows as read.** `token_embd` and the n-gram table stay on the host and are read per token
   (`qwen4/batch/host.rs`, 16 table rows and one embedding row). Before a row is decoded, the
   block or two it lies in are summed and compared.
3. **Weights at upload.** Each tensor's bytes are summed block by block as they are handed to the
   upload and compared with the sidecar. This closes case 2 above.
4. **On a mismatch.** The block is read again from disk with `O_DIRECT`, past the page cache; the
   report names file, tensor, row or offset, and for every differing byte the value in the page
   cache and the value on disk, and which of the two agrees with the sidecar: bad page in RAM or
   bad block on disk. Gates fail; a server drops the page, re-reads and continues.
5. **End of run (optional).** Every table block touched in the run is summed again (a bitmap of
   7 million bits for Flash-Next's table), for a page that went wrong after its last use.

Switch `DECODRS_VERIFY_HOST=1`; without a sidecar it says so once and runs unchecked.

Costs. These are estimates from the file sizes and a hashing speed of a few GB/s per core; none
was measured.

| | cost |
|---|---|
| sidecar size | 0.6 % of the shard: about 170 MB for the 28.8 GB table shard, 220 MB for the general weights shard, 175 MB for the coder's, 110 + 63 MB for the 35B's two |
| building it, once per file | 20-30 s per shard from a warm cache, 3-4 minutes cold (145 MB/s seen on these disks) |
| per decode token | 17-18 blocks, about 72 KiB summed: 10-20 microseconds against a 10.5 ms pass (0.1-0.2 %) |
| per 256-row prompt chunk | about 18 MiB summed, 3-5 ms on one core, under 1 ms across the cores already used for decoding, against about 110 ms |
| per load | 27-35 GiB summed: 5-10 s on 2-4 cores, on loads of 50-245 s |
| end-of-run pass | under a second for a gate run; 10-30 s warm for a session that touched the whole table |

Verifying each block once per process and relying on the end-of-run pass brings the per-token
cost near zero, at the price of noticing a later change only at the end.

Still not covered: host memory that is not file-backed (decoded rows, staging buffers), device
buffers that are not weights (cache pages, state, arena), and a wrong computation on correct
data. A fault there affects single passes rather than a whole process. The sidecar itself going
wrong in memory would raise a false alarm that the `O_DIRECT` read resolves.

Estimated work: about a day with tests, most of it the partial blocks at tensor boundaries in
the upload path and the `O_DIRECT` classification.

## Running regressions meanwhile

Set `DECODRS_Q4_STRICT_FINGERPRINTS=1` on every gate run: a run whose bits differ from the record
fails, whatever the cause. Add `DECODRS_VERIFY_RESIDENT=1` when the time allows: if the cause is
a device weight, the report names the card. A result from a run without either is unverified
unless a second run reproduces its bits.
