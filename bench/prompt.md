# Bonsai 2 + opencode benchmark runbook

How to re-run every benchmark in `PROFILING.md` and the Bonsai 2 Agent Benchmarks
dashboard from a cold start. Written for a fresh LLM session with no memory of the
original run. Read the **Gotchas** section before running anything — most of it is
mistakes that were actually made and cost time.

Host it was built on: Omarchy (Arch), RTX 3080 10 GB, 62 GB RAM, kernel 7.2.x.

---

## Links and companion files

| | |
|---|---|
| Results dashboard | https://claude.ai/artifact/3VB1UMzqUkptma7NnRNEGS |
| Narrative write-up | `/home/ling/workarea/profiletest/PROFILING.md` |
| This runbook | `/home/ling/workarea/profiletest/RUNBOOK.md` |
| Raw measurement data | `/home/ling/workarea/profiletest/ds_*.json` (plain row arrays) |
| Per-run harness output | `/home/ling/workarea/profiletest/bench_n{2,4,6}.{json,metrics,srvdelta}` |
| Generated code under test | `/home/ling/workarea/profiletest/run_n{2,4,6}/` |

---

## Baseline results — measured 2026-12-01

Compare any re-run against these. Desktop compositor held ~682 MiB throughout.
Server flags as in section 2 unless stated.

### A. Prefill vs decode (`-np 1`, `cache_prompt: false`, 96 tokens generated)

| Prompt tokens | Prefill ms | Prefill tok/s | Decode tok/s |
|---|---|---|---|
| 128 | 309 | 415 | 99.7 |
| 512 | 498 | 1029 | 102.1 |
| 2048 | 1801 | 1137 | 100.9 |
| 8192 | 7149 | 1146 | 92.6 |
| 16384 | 14847 | 1104 | 83.7 |
| 32768 | 32021 | 1023 | 69.9 |

Prefill peaks at **~1146 tok/s** around 8K then declines. Decode falls **100 → 69.9 tok/s**
from shallow to 32K depth. KV cache ≈ **26 KiB/token** at `q4_0`.

### B. Prefix cache (same 16,384-token prompt twice, `cache_prompt: true`)

| | Prefill |
|---|---|
| cold | 14922 ms |
| warm | 106 ms |

**141× faster.** Highest-value setting on the stack.

### C. Real single-agent loop (7 consecutive opencode turns, 12.6–13.4K context held)

Prefill **22–159 tokens/turn** (159–313 ms); decode **56–314 tokens/turn** (666–3880 ms)
at **77–85 tok/s**. Decode is **70–96% of each turn** — because prefix caching is already
working, prefill is *not* the bottleneck in real agent use. Do not tune prefill.

### D. Concurrency scaling (`-np 6 -c 16384`, every stream pinned to 200 tokens)

| Streams | Wall s | Aggregate tok/s | vs 1 | Per-stream tok/s |
|---|---|---|---|---|
| 1 | 2.61 | 76.5 | 1.00× | 86.8 |
| 2 | 3.63 | 110.3 | 1.44× | 58.0 |
| 4 | 5.19 | 154.2 | 2.02× | 41.1 |
| 6 | 6.54 | 183.5 | **2.40×** | 32.9 |

Total throughput scales sublinearly; each stream gets 2.6× slower.

### E. Slot count vs context ceiling

| Slots | Max total ctx | Ctx per slot | VRAM MiB | Fits opencode (~13K) |
|---|---|---|---|---|
| 1 | 73728 | 73728 | 9854 | yes |
| 2 | 65536 | 32768 | 9896 | yes |
| 4 | 40960 | 10240 | 9840 | **no** |
| 6 | 16384 | 2816 | 9830 | **no** |

OOM points: 4 slots @49152, 6 slots @32768 and @24576, 8 slots @49152 and @73728.

### F. opencode subagents (`-np 2 -c 57344` for all three runs)

| Workers | Wall s | Task calls | LLM calls | Decode tokens | Agg tok/s | Per-slot tok/s | Tests |
|---|---|---|---|---|---|---|---|
| 2 | 39.70 | 2 | 16 | 2871 | 72.3 | 62.0 | 2 passed |
| 4 | 57.31 | 4 | 21 | 3185 | 55.6 | 48.3 | 2 passed |
| 6 | 72.85 | 6 | 31 | 4920 | 67.5 | 51.4 | 2 passed |

All three produced working code. The model dispatched the requested worker count every
time. **More workers was strictly slower** for the same deliverable: delegation added
coordination cost (16 → 31 LLM calls) while only 2 slots existed, so extra workers queued.

---

## 0. Inventory — check before anything else

```bash
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
ls -la /home/ling/workarea/Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf   # 7012820512 bytes exactly
ls /home/ling/workarea/bonsai2-bin/bonsai2-small-gpu-linux-x64-cuda12.4-sm86-sm89-285542d/bin
command -v hf opencode herdr
```

| Thing | Location |
|---|---|
| Model (7.01 GB) | `/home/ling/workarea/Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf` |
| Prebuilt server (sm86/sm89) | `/home/ling/workarea/bonsai2-bin/bonsai2-small-gpu-linux-x64-cuda12.4-sm86-sm89-285542d/` |
| Interactive launcher | `/home/ling/workarea/serve-bonsai2.sh` |
| Benchmark launcher (`-np`/`-c`) | `/home/ling/workarea/profiletest/serve-bench.sh` |
| Subagent harness | `/home/ling/workarea/profiletest/bench_subagents.sh` |
| Concurrency harness | `/home/ling/workarea/profiletest/concurrency_bench.py` |
| Prefill/decode harness | `/home/ling/workarea/profiletest/profile_bonsai.py` |
| opencode config | `~/.config/opencode/opencode.json` |

If the model is missing: `hf download sudoingX/Ternary-Bonsai-2-27B-PTQ1_0-MTP-GGUF Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf --local-dir /home/ling/workarea`

If the server binary is missing, get the **prebuilt** tarball from the same repo —
do not build from source, see Gotcha 1:
`hf download sudoingX/Ternary-Bonsai-2-27B-PTQ1_0-MTP-GGUF bonsai2-small-gpu-linux-x64-cuda12.4-sm86-sm89-285542d.tar.gz --local-dir /home/ling/workarea`

---

## 1. Do NOT try vLLM

vLLM cannot load this model. This was verified, not assumed; do not spend time on it.

- 402 of 867 tensors are ggml type **143** (`PTQ1_0`), 96 more are type **30** — both exist
  only in the `bonsai2` llama.cpp fork.
- The upstream `gguf` Python package throws `ValueError: np.uint32(143) is not a valid
  GGMLQuantizationType`, so you cannot even read the tensor table with it.
- GGUF arch string is `qwen35`, which appears nowhere in vLLM 0.30.0.
- vLLM 0.30.0 in `/home/ling/workarea/.venv` has no GGUF quantisation backend file and no
  `gguf` module installed.
- Even if all that were fixed, vLLM's GGUF path dequantises to fp16 → ~54 GB for 27B
  against 10 GB of VRAM.

Benchmark the llama.cpp stack instead. That is what these harnesses do.

---

## 2. Start the Bonsai server

Two launchers. Both point at the prebuilt binary and set `LD_LIBRARY_PATH` to its
bundled CUDA libs.

**Interactive / single-agent use** — `serve-bonsai2.sh`, 1 slot:

```bash
CTX=49152 PORT=8899 /home/ling/workarea/serve-bonsai2.sh
```

**Benchmarking** — `serve-bench.sh`, explicit slots:

```bash
NP=2 CTX=57344 PORT=8899 nohup /home/ling/workarea/profiletest/serve-bench.sh \
  > /home/ling/workarea/profiletest/oc-bench.log 2>&1 &
```

Wait for readiness and confirm the slot geometry — never assume it:

```bash
L=/home/ling/workarea/profiletest/oc-bench.log
for i in $(seq 1 80); do sleep 2
  grep -q "listening on" "$L" && break
  grep -qi "out of memory\|model loading error" "$L" && { echo OOM; break; }
done
grep -oE "n_slots = [0-9]+|n_ctx_slot = [0-9]+" "$L" | head -2
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
curl -s -m 5 -o /dev/null -w "health %{http_code}\n" http://127.0.0.1:8899/health
```

`n_ctx_slot` is `CTX / NP`. Flags both launchers set: `-ngl 99 -fa on -ctk q4_0 -ctv q4_0
--jinja --reasoning-effort medium --spec-type draft-mtp --spec-draft-n-max 1`, plus
`GGML_CUDA_BATCH_INVARIANT=1`.

### Re-probe the context ceiling every session

**It moves**, because the desktop compositor's VRAM use varies (543 MiB and 1015 MiB were
both observed). Probe before trusting any number:

```bash
cd /home/ling/workarea
for CTX in 73728 65536 57344 49152; do
  L=/home/ling/workarea/profiletest/probe$CTX.log
  CTX=$CTX PORT=8899 ./serve-bonsai2.sh > "$L" 2>&1 &
  P=$!; ok=""
  for i in $(seq 1 75); do sleep 2
    grep -q "listening on" "$L" 2>/dev/null && { ok=OK; break; }
    grep -qi "out of memory\|model loading error" "$L" 2>/dev/null && { ok=OOM; break; }
  done
  echo "CTX=$CTX -> ${ok:-TIMEOUT} VRAM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  kill $P 2>/dev/null; wait $P 2>/dev/null; sleep 5
  [ "$ok" = OK ] && break
done
```

Ceilings measured on 2026-12-01 with ~682 MiB desktop. **Leave at least 200 MiB free** or a
browser tab will OOM the server mid-run:

| Slots (`-np`) | Max total `-c` | Ctx per slot |
|---|---|---|
| 1 | 73728 | 73728 |
| 2 | 65536 | 32768 |
| 4 | 40960 | 10240 |
| 6 | 16384 | 2816 |

---

## 3. Configure and start opencode

opencode talks to the server over its OpenAI-compatible endpoint. Config lives at
`~/.config/opencode/opencode.json`. **Back it up first** — it is a global file.

```bash
cp ~/.config/opencode/opencode.json /home/ling/workarea/profiletest/opencode.json.bak
```

Minimum viable provider block:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "bonsai": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Bonsai 2 27B (local llama.cpp)",
      "options": { "baseURL": "http://127.0.0.1:8899/v1", "apiKey": "local" },
      "models": {
        "bonsai2-27b": {
          "name": "Ternary-Bonsai-2-27B PTQ1_0 MTP",
          "tool_call": true,
          "reasoning": true,
          "limit": { "context": 28672, "output": 4096 }
        }
      }
    }
  },
  "model": "bonsai/bonsai2-27b",
  "subagent_depth": 1,
  "agent": { "worker1": { "mode": "subagent", "model": "bonsai/bonsai2-27b", "...": "..." } }
}
```

Set `limit.context` to the server's actual `n_ctx_slot`, or opencode will overrun the slot.

Apply and verify — always check tool-calling before relying on it:

```bash
opencode reload
opencode models | grep -i bonsai          # expect: bonsai/bonsai2-27b

curl -s -m 180 http://127.0.0.1:8899/v1/chat/completions -H 'Content-Type: application/json' -d '{
 "model":"bonsai2-27b",
 "messages":[{"role":"user","content":"List the files in /tmp using the tool."}],
 "tools":[{"type":"function","function":{"name":"list_dir","parameters":{"type":"object",
   "properties":{"path":{"type":"string"}},"required":["path"]}}}],
 "max_tokens":900}' | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d["choices"][0]["finish_reason"])'
# expect: tool_calls
```

### Driving opencode in the herdr pane

`herdr` is the terminal workspace manager. `herdr pane list` shows pane ids; the LLM's own
pane is the focused one, and "the pane below" is the other pane in the same tab (it was
`w1:p6`; **do not hardcode this**, re-read `herdr pane layout` and compare `rect.y`).

```bash
herdr pane layout                                    # find the pane below by rect.y
herdr pane run w1:p6 "cd /home/ling/workarea/profiletest && opencode"
herdr pane wait-output w1:p6 --regex "Ask anything" --timeout 90 --source visible
herdr pane send-text w1:p6 'your prompt here'
herdr pane send-keys  w1:p6 enter
herdr pane read w1:p6 --source recent --lines 40 --format text
```

For scripted benchmarking use the non-interactive form instead — it is measurable:

```bash
opencode run --auto --archived --format json --title "label" "the prompt"
```

---

## 4. Benchmark A — prefill vs decode

Server: `NP=1`. Sweeps prompt length with caching off, 96 tokens generated per request.

```bash
cd /home/ling/workarea && .venv/bin/python -I profiletest/profile_bonsai.py
# writes profiletest/profile_results.json
```

Then the prefix-cache effect — same 16K prompt twice with `cache_prompt: true`.
Cold ≈ 14922 ms, warm ≈ 106 ms (141×).

## 5. Benchmark B — concurrency scaling

Server: `NP=6 CTX=16384` (small synthetic prompts fit in 2816/slot).

```bash
NP=6 CTX=16384 nohup /home/ling/workarea/profiletest/serve-bench.sh \
  > /home/ling/workarea/profiletest/sweep.log 2>&1 &
# wait for "listening on", then:
/home/ling/workarea/profiletest/.venv/bin/python -I \
  /home/ling/workarea/profiletest/concurrency_bench.py
# writes profiletest/concurrency_results.json
```

Fires 1, 2, 4, 6 concurrent streams. **Every stream must use `ignore_eos: true`, an
identical prompt and a fixed `n_predict`** — see Gotcha 6.

Expected: aggregate 76 → 110 → 154 → 184 tok/s (2.40× at 6); per-stream 87 → 58 → 41 → 33.

## 6. Benchmark C — opencode subagents (2 / 4 / 6)

Server: `NP=2 CTX=57344` held constant for all three runs, so worker count is the only
variable.

```bash
cd /home/ling/workarea/profiletest
for N in 2 4 6; do ./bench_subagents.sh $N; done
```

The harness per run: wipes the run dir, marks the server log offset, times
`opencode run`, parses the log delta for prefill/decode tokens and ms, counts `task`
tool calls and slots used, then runs pytest. Outputs `bench_n<N>.{json,metrics,srvdelta,err}`.

Verify independently — do not trust the harness's captured pytest line (Gotcha 13):

```bash
for N in 2 4 6; do cd /home/ling/workarea/profiletest/run_n$N
  echo "N=$N -> $(/home/ling/workarea/profiletest/.venv/bin/python -m pytest -q 2>&1 \
    | grep -E 'passed|failed|error' | tail -1)"; done
```

Expected: all three `2 passed`; wall 39.7 / 57.3 / 72.9 s; LLM calls 16 / 21 / 31;
task calls equal to N every time.

## 7. Rebuild the dashboard

Data files `profiletest/ds_*.json` are plain row arrays. Upload each as an artifact asset
(`asset: true`), then write `dash/meta`, one `datasets/<id>` per file and `files/index.html`
through the ArtifactData tool. The page source is `profiletest/dash/index.html`; every
figure is bound to a dataset or a `dash.calc`, so refreshed data files update the page
without editing HTML. Dashboard link is in **Links and companion files** above.

---

## Gotchas

1. **Do not build llama.cpp from source.** The prebuilt tarball is built for sm86/sm89 and
   the RTX 3080 is sm_86 — it just works, no CUDA toolkit needed. If you do build: `nvcc`
   is 13.4 but Arch's `cuda` pins gcc 15 while system gcc is 16.x, so you need
   `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15`. A self-built binary also won't find the
   bundled CUDA libs in `bonsai2-bin/lib`.
2. **`pkill -f "bin/llama-server"` kills your own shell.** The pattern matches the pkill
   command line itself. Use a character class: `pkill -f "llama-serve[r]"`.
3. **`bc` is not installed.** Use `python3 -c` for arithmetic in shell scripts. The first
   version of the harness lost every wall-clock measurement to this.
4. **The VRAM ceiling moves between sessions** with desktop compositor use. Always re-probe
   (section 2) and keep ≥200 MiB free. At 11 MiB free a notification will OOM the server.
5. **Slot count costs VRAM non-linearly.** Usable total context does not divide, it
   collapses: 73728 → 65536 → 40960 → 16384 for 1/2/4/6 slots, because each slot adds its
   own compute buffers and MTP draft context. 6 slots gives 2816 tokens each, far below
   opencode's ~13K need, so you cannot give 4+ opencode agents their own slots on 10 GB.
6. **Concurrency benchmarks need `ignore_eos` and identical prompts.** Without it, streams
   hit end-of-sequence at different points, so summed tokens and max wall-clock disagree
   and aggregate throughput looks *flat* (a wrong 1.00× conclusion) when it actually scales
   2.40×. This mistake was made and corrected; do not repeat it.
7. **`uv init` inside `/home/ling/workarea` hijacks the venv.** It adds the new dir to
   `[tool.uv.workspace] members` in the root `pyproject.toml` and makes it share the root
   vLLM venv. Create a standalone venv instead: `uv venv` inside the project dir, and
   restore the root members list if you tripped this.
8. **The root `.venv` has a broken `transformers`** — `huggingface-hub==2.0.0` is installed
   but transformers pins `<2.0`, so `import transformers` raises ImportError there. Unrelated
   to the benchmarks but it will confuse you if you poke at vLLM.
9. **llama.cpp accepts any `model` string**, so use a short alias (`bonsai2-27b`) in
   opencode. A model id containing the full `.gguf` path works but is fragile in
   `provider/model` parsing.
10. **`opencode run --format json` emits JSONL**, one object per line — `json.load()` fails
    with "Extra data". Parse line by line. Useful line types: `step_start`, `text`,
    `tool_use`, `step_finish`, each with a ms `timestamp`.
11. **`gguf` Python cannot read this file.** To inspect metadata, parse the GGUF header
    manually. When reading the KV section, **consume every array element** — reading only
    the first few desyncs the byte stream and you get a bogus `KeyError` on a type id.
12. **`eval time = ... ms / ... tokens` also matches `prompt eval time = ...`.** A naive
    regex double-counts; subtract the prefill totals from the combined totals.
13. **Don't scrape pytest's result with `tail -2 | head -1`** — the warnings summary pushes
    a docs URL into that slot. `grep -E 'passed|failed|error' | tail -1`.
14. **`--reasoning-effort medium` spends tokens on reasoning first.** With a low
    `max_tokens` the reply's `content` comes back empty while `reasoning_content` holds the
    text. That is not a failure; raise the budget.
15. **`herdr pane read --format text` writes plain text to stdout**, not JSON, even though
    other `herdr` subcommands return JSON. Don't pipe it into a JSON parser.
16. **Give each subagent its own output file.** Concurrent workers editing one shared file
    collide. The harness has each worker write its own router/test module and keeps the
    tests self-contained, importing only their own module.
17. **Scratchpad dirs do not survive reboots.** Keep anything worth having under
    `/home/ling/workarea/profiletest/`.

## Known confound

In Benchmark C the deliverable is fixed but the decomposition changes, so work per worker
shrinks as N rises. The 2/4/6 runs are not equal-weight and should not be read as a clean
scaling curve — they answer "can the box do it, and what does it cost". For clean
throughput scaling use Benchmark B, which holds the work per stream identical.
