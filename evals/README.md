# evals/

Prompts to replay against any model, and the tools to do it. `coding/` has 20 Python and 20 Rust
prompts; 10 tasks appear in both languages (`pair`), so the two can be compared on the same problem.
32 of the 40 have a `test` that runs on the answer.

```bash
decodrs-server -m MODEL.gguf -np 4 -c 32768 &
uv run evals/generate.py OUT                 # answers.jsonl, docs.jsonl
uv run evals/check.py OUT                    # results.jsonl; needs bwrap and rustc
cargo run --release -p decodrs-engine --example q4_record -- \
    MODEL.gguf OUT/docs.jsonl OUT/acts --layers 0,10,20,30,39 --max-tokens 8192
python3 tools/trace_viewer/server.py OUT/acts
```

- A larger set, from public benchmarks: `fetch.py`, then `generate.py --prompts` (`docs/sae-dataset.md`).
- Any other OpenAI-compatible server: `generate.py OUT --chat --url URL --model NAME`, with
  `EVAL_API_KEY` in the environment if it needs a key. That gives answers but no `docs.jsonl`.
- `docs.jsonl` holds token ids of the model that answered: record it with the same model.
- Line `n` of `docs.jsonl` is document `n` of the recording, and line `n` of `answers.jsonl` and
  `results.jsonl`. `prompt_tokens` is where the answer starts.
- Sampling is greedy by default. Runs with several requests at once can still differ on other servers.
- `check.py` runs model-written code in bubblewrap: no network, no home directory, limited time and memory.
