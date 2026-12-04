# bench/

- `qbench.py`: single-stream speed through one server.
- `agentbench.py`: workload benchmark for a coding harness with subagents (design: `docs/agentic-serving.md`, sections 1 and 7). Standard library only; `python3 bench/agentbench.py --help` explains the trace format and what each number means.
- `test_agentbench.py`: tests, `python3 -m unittest discover -s bench` (localhost only, about 10 s).

```
python3 bench/agentbench.py gen --out trace.json --server http://127.0.0.1:8080   # 15K-token prefix, 6 subagents
python3 bench/agentbench.py run http://127.0.0.1:8080 --trace trace.json --label decodrs --out decodrs.json
python3 bench/agentbench.py compare llama.json decodrs.json
```

Without `--server`, `gen` assumes 4 characters per token; with it, the ratio is measured via `/tokenize` or one chat request. Either way the run reports the server's real token counts.

## Trace format (`agentbench-trace/1`)

A session is `agents`; an agent is an ordered list of `turns` addressed `"<agent id>.<index>"`. A turn has `append` (messages new in this turn; turn 0 holds system and user), `reply` (the recorded assistant message, may be null on the last turn), `max_tokens`, `think_ms` (the harness running tools, before sending) and optional `after` (turn ids that must have finished). Tools are listed once at trace level or per agent. The messages of turn k are every earlier `append` and `reply`, then this `append`, so later turns contain the earlier ones.

A turn is sent after its own agent's previous turn and all `after` turns finished (a failed turn counts as finished), then `think_ms * --time-scale`. Example: subagents' turn 0 has `"after": ["lead.1"]`; the lead's turn 2 has `"after"` = every subagent's last turn.

Replies: by default the trace's assistant messages are fixed, so every server gets byte-identical prompts and runs are comparable. `--live-replies` uses the server's own replies (tool call ids rewritten to the trace's by position), which exercises its real cache behaviour but makes prompts differ between runs.

## Converting a log

`agentbench.py convert LOG --out trace.json`. LOG is a JSONL file or a directory of `.json` files. Each record is a chat request body, or `{"t": seconds, "t_end": seconds?, "agent": "name"?, "body": {...}}`. Requests chain into one agent when the earlier request's messages are a strict prefix of the later one and the next message is the assistant reply. `think_ms` is the gap between the earlier request (its `t_end` if given, else `t`) and the later one; `after` cannot be recovered, so converted traces use start offsets only.

## Caveats

Client-side time to first token includes server queueing. A warm server cache answers a repeated run from cache: pass a different `--salt` per run. Cached-token figures are only what the server reports.

## throughput.py: aggregate tokens per second under concurrency

Standard-library client for any OpenAI-compatible server (decodrs-server, llama-server, vLLM).
Sends N streamed `/v1/completions` requests, either closed-loop (`--concurrency C` in flight)
or open-loop (`--rate R` Poisson arrivals per second). Prompts are a seeded mix of 16-512
tokens (common one-token words, so every server gets the same text), generation is greedy with a
seeded 64-256 `max_tokens` and `ignore_eos`, so each server is asked for the same number of
tokens. `--shared-prefix T` prepends one T-token common prefix to every request.

    python3 bench/throughput.py http://127.0.0.1:8090 --label x --out x.json --n 256 --concurrency 64
    python3 bench/throughput.py http://127.0.0.1:8090 --n 256 --concurrency 64 --shared-prefix 1000

Reports aggregate generated tok/s (generated tokens / wall time), median per-request decode
tok/s, median and p95 time to first token, wall time and errors. The prompt length is
approximate (one word is about one token); the server's `usage.prompt_tokens` is recorded.
