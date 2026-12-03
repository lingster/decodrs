#!/usr/bin/env python3
"""Workload benchmark for a coding harness that runs subagents, against any
OpenAI-compatible server (decodrs-server, llama-server, vLLM). Standard library only.

  agentbench.py gen     --out TRACE.json [--system-tokens 15000 --subagents 6 --turns 5 ...]
  agentbench.py convert LOG --out TRACE.json
  agentbench.py run     URL --trace TRACE.json --label NAME --out RUN.json [--live-replies ...]
  agentbench.py compare A.json B.json [C.json ...]

The headline number is the WALL TIME of the whole session: from the first request
being due to the last reply finishing. Everything else explains it.

TRACE FORMAT (JSON, "agentbench-trace/1")
-----------------------------------------
  {
    "format": "agentbench-trace/1",
    "meta":  {...free-form: generator parameters, token estimates...},
    "tools": [...OpenAI tool definitions, optional default for all agents...],
    "agents": [
      {"id": "lead",                      # unique; must not contain "."
       "tools": [...],                    # optional, overrides the trace-level tools
       "turns": [                         # ordered; turn k is addressed as "<id>.<k>"
         {"append": [msg, ...],           # messages new in this turn (turn 0: system + user)
          "reply":  msg | null,           # the assistant message recorded for this turn
          "max_tokens": 80,               # optional (default 128)
          "think_ms": 1500,               # delay before sending: the harness running tools
          "after": ["lead.1", ...]}       # optional: turns that must have finished first
       ]}
    ]
  }

* Messages of turn k = for every j < k: append_j + [reply_j], then append_k. So a later turn
  contains the agent's earlier messages and the shared prefix is byte-identical by construction.
* A turn is sent when (a) the agent's previous turn has finished, (b) every turn in `after`
  has finished, and then (c) think_ms (times --time-scale) has passed. An agent whose first
  turn has no `after` starts at time 0 plus think_ms. A failed turn counts as finished, so a
  failure never hangs the session; it is reported.
* Replies. DEFAULT is FIXED replies: the assistant message from the trace is placed in later
  turns, whatever the server actually said. Every server then sees byte-identical prompts, so
  runs are comparable and prompt-token counts match across servers. With --live-replies the
  assistant message is taken from the server's own streamed reply (text and tool calls; tool
  call ids are rewritten to the trace's ids by position so tool results still match). That
  exercises the real cache behaviour (the server's own output is what it must find in its
  cache) but prompts then differ between servers and runs, and a short max_tokens can cut a
  tool call in half. If a live request fails, the trace's reply is used for that turn.
* The runner sends temperature 0, stream=true, stream_options.include_usage=true.

WHAT THE NUMBERS MEAN (and do not)
----------------------------------
 wall_s          client clock, session start to last reply. Includes think_ms (scaled) on
                 the critical path, so compare runs with the same --time-scale only.
 gen_tok_s       total completion tokens / wall_s. Diluted by think time; a throughput of
                 the session, not of the server.
 ttft p50/p95    per request, from sending the request to the first streamed token, measured
                 on the client. It INCLUDES the server's queueing (waiting for another
                 request to finish) and prefill; it also includes network and HTTP setup.
                 It does NOT include time the runner held a request back for
                 --concurrency-cap (reported separately as cap_wait_s per request).
 decode_tok_s    per request: (completion tokens - 1) / (last token time - first token
                 time). A per-stream speed seen by one client while others run, not the
                 server's aggregate. Absent for 1-token replies. Needs usage; server batching
                 of several tokens per chunk makes it too high.
 prompt tokens   from the server's usage. "evaluated" = prompt - cached, where the server
                 reports cached tokens (llama-server timings.cache_n, or OpenAI
                 usage.prompt_tokens_details.cached_tokens). prefix_hit_rate = cached /
                 prompt over the requests that report it; "n/a" if none do. A server that
                 reports nothing can still cache; this number only counts what it says.
 peak_in_flight  most requests in flight at once, counted on the client.
 errors          HTTP errors, error events, a stream that ended without [DONE] (dropped
                 connection), timeouts, connection failures. Each is a row in RUN.json
                 with its message; none is dropped from the counts. Errored requests are
                 excluded from the ttft and decode statistics.
 Cache state: a server that keeps its cache between runs will answer a repeated run from
 cache. Pass --salt to put a different tag at the start of the first message (same tag in
 every request of the run, so sharing inside the run is unaffected).

CONVERTING A LOG
----------------
 `convert LOG` reads a JSONL file (or a directory of .json files, read in name order). Each
 record is a chat-completion request body ({"messages": [...], ...}) or an envelope
 {"t": seconds, "t_end": seconds (optional), "agent": "name" (optional), "body": {...}}.
 Requests are chained into agents: a request continues an agent when that agent's last
 request is a strict prefix of its messages and the next message is the assistant reply. The
 reply and the new messages are then split out. Otherwise it starts a new agent. think_ms is
 the gap between the previous request (its t_end if given, else its t, so generation time is
 counted as think time) and this one; a new agent starts at its offset from the first
 request. `after` cannot be recovered from a log, so the converted trace has none.
"""
import argparse, concurrent.futures, hashlib, http.client, json, os, random, statistics
import sys, threading, time, urllib.parse
import urllib.request

FORMAT = "agentbench-trace/1"
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- trace model

def turn_id(agent, k):
    return f"{agent['id']}.{k}"


def validate(trace):
    """Raise ValueError unless the trace is well formed and its dependencies acyclic."""
    if trace.get("format") != FORMAT:
        raise ValueError(f"not an {FORMAT} trace")
    ids, nodes = set(), {}
    for a in trace["agents"]:
        if "." in a["id"] or a["id"] in ids:
            raise ValueError(f"bad or duplicate agent id {a['id']!r}")
        ids.add(a["id"])
        if not a["turns"]:
            raise ValueError(f"agent {a['id']} has no turns")
        for k, t in enumerate(a["turns"]):
            if not t.get("append"):
                raise ValueError(f"{turn_id(a, k)} has no messages")
            deps = list(t.get("after") or [])
            if k:
                deps.append(turn_id(a, k - 1))
            nodes[turn_id(a, k)] = deps
    for n, deps in nodes.items():
        for d in deps:
            if d not in nodes:
                raise ValueError(f"{n} waits for unknown turn {d}")
    state = {}
    def visit(n):
        if state.get(n) == 1:
            raise ValueError(f"dependency cycle through {n}")
        if state.get(n) == 2:
            return
        state[n] = 1
        for d in nodes[n]:
            visit(d)
        state[n] = 2
    sys.setrecursionlimit(max(1000, 4 * len(nodes)))
    for n in nodes:
        visit(n)


def agent_messages(agent, k, replies):
    """Messages sent for turn k; `replies[j]` overrides the trace's reply of turn j."""
    out = []
    for j in range(k):
        out += agent["turns"][j]["append"]
        r = replies.get(j, agent["turns"][j].get("reply"))
        if r is not None:
            out.append(r)
    return out + agent["turns"][k]["append"]


# ----------------------------------------------------------- client-side stream

def read_text(p):
    with open(p) as f:
        return f.read()


def read_json(p):
    with open(p) as f:
        return json.load(f)


def write_json(p, obj, **kw):
    with open(p, "w") as f:
        json.dump(obj, f, **kw)


def percentile(xs, q):
    """Linear-interpolated percentile, q in 0..100. None for an empty list."""
    xs = sorted(xs)
    if not xs:
        return None
    pos = (len(xs) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def consume_stream(lines, t0, clock=time.perf_counter, deadline=None):
    """Read SSE lines (bytes or str) of one chat completion and return the measurements.

    Never raises on a bad stream: the problem is in the returned "error". ttft_s is from t0
    (the send time) to the first non-empty content/reasoning/tool-call piece.
    """
    res = {"error": None, "ttft_s": None, "decode_tok_s": None, "prompt_tokens": None,
           "completion_tokens": None, "cached_tokens": None, "pieces": 0, "text": "",
           "tool_calls": [], "t_first": None, "t_last": None}
    first = last = None
    text, calls, usage, timings, done = [], {}, None, None, False
    try:
        for raw in lines:
            if deadline is not None and clock() > deadline:
                res["error"] = "timeout"
                break
            line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            ev = json.loads(data)
            if ev.get("error"):
                e = ev["error"]
                res["error"] = "server error event: " + (e.get("message", str(e)) if isinstance(e, dict) else str(e))
                break
            usage = ev.get("usage") or usage
            timings = ev.get("timings") or timings
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("reasoning_content") or d.get("reasoning") or "") + (d.get("content") or "")
                if d.get("content"):
                    text.append(d["content"])
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    c["id"] = tc.get("id") or c["id"]
                    f = tc.get("function") or {}
                    c["name"] += f.get("name") or ""
                    c["arguments"] += f.get("arguments") or ""
                    piece = piece or " "
                if piece:
                    now = clock()
                    first = first if first is not None else now
                    last = now
                    res["pieces"] += 1
    except Exception as e:  # dropped connection, timeout, bad JSON, ...
        res["error"] = f"{type(e).__name__}: {e}"
    if res["error"] is None and not done:
        res["error"] = "stream ended without [DONE] (connection dropped?)"
    res["text"] = "".join(text)
    res["tool_calls"] = [calls[i] for i in sorted(calls)]
    if first is not None:
        res["ttft_s"] = first - t0
        res["t_first"], res["t_last"] = first, last
    if usage:
        res["prompt_tokens"] = usage.get("prompt_tokens")
        res["completion_tokens"] = usage.get("completion_tokens")
        det = usage.get("prompt_tokens_details") or {}
        if (timings or {}).get("cache_n") is not None:
            res["cached_tokens"] = timings["cache_n"]
        elif det.get("cached_tokens") is not None:
            res["cached_tokens"] = det["cached_tokens"]
    n = res["completion_tokens"]
    if n and n > 1 and first is not None and last > first:
        res["decode_tok_s"] = (n - 1) / (last - first)
    return res


def open_stream(base, path, body, timeout):
    u = urllib.parse.urlsplit(base)
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    conn = cls(u.hostname, u.port, timeout=timeout)
    conn.request("POST", u.path.rstrip("/") + path, json.dumps(body),
                 {"Content-Type": "application/json", "Accept": "text/event-stream"})
    return conn, conn.getresponse()


def one_request(base, body, timeout):
    """Send one streamed chat request; always returns a measurement dict."""
    t0 = time.perf_counter()
    conn = None
    try:
        conn, resp = open_stream(base, "/v1/chat/completions", body, timeout)
        if resp.status != 200:
            msg = resp.read(300).decode("utf-8", "replace").strip()
            r = consume_stream([], t0)
            r["error"] = f"HTTP {resp.status}: {msg}"
        else:
            r = consume_stream(resp, t0, deadline=t0 + timeout)
    except Exception as e:
        r = consume_stream([], t0)
        r["error"] = f"{type(e).__name__}: {e}"
    finally:
        if conn:
            conn.close()
    r["t_send"], r["t_end"] = t0, time.perf_counter()
    return r


# ----------------------------------------------------------------------- runner

class Runner:
    def __init__(self, base, trace, model="x", cap=0, time_scale=1.0, live=False,
                 timeout=600.0, salt="", cache_prompt=True, sender=None):
        validate(trace)
        self.base, self.trace, self.model = base.rstrip("/"), trace, model
        self.live, self.scale, self.timeout, self.salt = live, time_scale, timeout, salt
        self.cache_prompt = cache_prompt
        self.sender = sender or one_request
        self.sem = threading.Semaphore(cap) if cap and cap > 0 else None
        self.done = {turn_id(a, k): threading.Event() for a in trace["agents"] for k in range(len(a["turns"]))}
        self.lock = threading.Lock()
        self.inflight = self.peak = 0
        self.records = []
        self.start = None

    def body(self, agent, k, replies):
        t = agent["turns"][k]
        msgs = agent_messages(agent, k, replies)
        if self.salt and msgs and isinstance(msgs[0].get("content"), str):
            msgs = [dict(msgs[0], content=f"[{self.salt}] " + msgs[0]["content"])] + msgs[1:]
        b = {"model": self.model, "messages": msgs, "max_tokens": t.get("max_tokens", 128),
             "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
        tools = agent.get("tools", self.trace.get("tools"))
        if tools:
            b["tools"] = tools
        if not self.cache_prompt:
            b["cache_prompt"] = False
        return b

    def live_reply(self, fixed, r):
        msg = {"role": "assistant", "content": r["text"] or None}
        if r["tool_calls"]:
            fixed_calls = (fixed or {}).get("tool_calls") or []
            msg["tool_calls"] = [
                {"id": (fixed_calls[i]["id"] if i < len(fixed_calls) else c["id"] or f"call_{i}"),
                 "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for i, c in enumerate(r["tool_calls"])]
        return msg

    def run_agent(self, agent):
        replies = {}
        for k, t in enumerate(agent["turns"]):
            tid = turn_id(agent, k)
            try:
                for d in t.get("after") or []:
                    self.done[d].wait()
                due = time.perf_counter()
                time.sleep(max(0.0, t.get("think_ms", 0) * self.scale / 1000.0))
                rec, raw = self.send(agent, k, tid, replies, due)
                if self.live and rec["error"] is None:
                    replies[k] = self.live_reply(t.get("reply"), raw)
            except BaseException as e:  # a bug must not hang the session
                rec = {"turn": tid, "agent": agent["id"], "error": f"runner: {type(e).__name__}: {e}"}
                with self.lock:
                    self.records.append(rec)
            finally:
                self.done[tid].set()

    def send(self, agent, k, tid, replies, due):
        body = self.body(agent, k, replies)
        if self.sem:
            self.sem.acquire()
        try:
            with self.lock:
                self.inflight += 1
                self.peak = max(self.peak, self.inflight)
            r = self.sender(self.base, body, self.timeout)
            with self.lock:
                self.inflight -= 1
        finally:
            if self.sem:
                self.sem.release()
        s = self.start
        rec = {"turn": tid, "agent": agent["id"], "index": k, "think_ms": agent["turns"][k].get("think_ms", 0),
               "t_send_s": r["t_send"] - s, "t_end_s": r["t_end"] - s,
               "cap_wait_s": max(0.0, r["t_send"] - due - agent["turns"][k].get("think_ms", 0) * self.scale / 1000.0),
               "ttft_s": r["ttft_s"], "decode_tok_s": r["decode_tok_s"],
               "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
               "cached_tokens": r["cached_tokens"], "n_messages": len(body["messages"]),
               "error": r["error"], "reply_head": (r["text"] or "")[:120]}
        with self.lock:
            self.records.append(rec)
        return rec, r

    def run(self):
        self.start = time.perf_counter()
        threads = [threading.Thread(target=self.run_agent, args=(a,), daemon=True) for a in self.trace["agents"]]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - self.start
        recs = sorted(self.records, key=lambda r: r.get("t_send_s", 1e18))
        return recs, summarize(recs, wall, self.peak)


def summarize(recs, wall, peak):
    ok = [r for r in recs if not r.get("error")]
    ttft = [r["ttft_s"] for r in ok if r.get("ttft_s") is not None]
    dec = [r["decode_tok_s"] for r in ok if r.get("decode_tok_s")]
    gen = sum(r["completion_tokens"] or 0 for r in ok)
    pt = sum(r["prompt_tokens"] or 0 for r in ok)
    rep = [r for r in ok if r.get("cached_tokens") is not None and r.get("prompt_tokens")]
    cached = sum(r["cached_tokens"] for r in rep)
    rep_prompt = sum(r["prompt_tokens"] for r in rep)
    return {
        "wall_s": wall, "requests": len(recs), "errors": len(recs) - len(ok),
        "completion_tokens": gen, "gen_tok_s": gen / wall if wall > 0 else 0.0,
        "ttft_p50_s": percentile(ttft, 50), "ttft_p95_s": percentile(ttft, 95),
        "decode_tok_s_p50": percentile(dec, 50),
        "prompt_tokens": pt,
        "cache_reported_requests": len(rep),
        "prompt_tokens_cached": cached if rep else None,
        "prompt_tokens_evaluated": (pt - cached) if rep and len(rep) == len(ok) else None,
        "prefix_hit_rate": cached / rep_prompt if rep_prompt else None,
        "peak_in_flight": peak,
        "requests_without_usage": sum(1 for r in ok if r.get("prompt_tokens") is None),
    }


def fmt(v, spec=".2f"):
    return "n/a" if v is None else format(v, spec)


def print_summary(label, s, recs):
    print(f"== {label}")
    print(f"  wall time            {fmt(s['wall_s'])} s   <- headline")
    print(f"  requests / errors    {s['requests']} / {s['errors']}")
    print(f"  generated tokens     {s['completion_tokens']}  ({fmt(s['gen_tok_s'], '.1f')} tok/s over the session)")
    print(f"  ttft p50 / p95       {fmt(s['ttft_p50_s'], '.3f')} / {fmt(s['ttft_p95_s'], '.3f')} s (client side, includes queueing)")
    print(f"  decode p50           {fmt(s['decode_tok_s_p50'], '.1f')} tok/s per stream")
    hit = s["prefix_hit_rate"]
    print(f"  prompt tokens        {s['prompt_tokens']} total, evaluated {fmt(s['prompt_tokens_evaluated'], 'd')}, "
          f"cached {fmt(s['prompt_tokens_cached'], 'd')}, hit rate {'n/a' if hit is None else f'{hit:.1%}'} "
          f"({s['cache_reported_requests']} requests report it)")
    print(f"  peak in flight       {s['peak_in_flight']}")
    for r in recs:
        if r.get("error"):
            print(f"  ERROR {r['turn']}: {r['error']}")


# ------------------------------------------------------------------ server probes

def post_json(url, body, timeout=60):
    r = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def calibrate_cpt(base, model="x"):
    """Characters per token as the server sees them: /tokenize if present, else one chat
    request's usage (the same probe bench_openai.py uses). None if neither works."""
    sample = read_text(os.path.join(HERE, "prompt.md"))[:4000]
    try:
        n = len(post_json(base + "/tokenize", {"content": sample}, 30)["tokens"])
        return len(sample) / n
    except Exception:
        pass
    try:
        r = post_json(base + "/v1/chat/completions", {"model": model, "max_tokens": 1, "temperature": 0,
                      "messages": [{"role": "user", "content": sample}]}, 120)
        return len(sample) / max(r["usage"]["prompt_tokens"], 1)
    except Exception:
        return None


def server_model(base):
    try:
        return json.load(urllib.request.urlopen(base + "/v1/models", timeout=30))["data"][0]["id"]
    except Exception:
        return "x"


# -------------------------------------------------------------------- generator

TOOL_NAMES = ["read", "write", "edit", "glob", "grep", "bash", "task", "webfetch", "todowrite",
              "todoread", "patch", "list", "lsp", "question", "skill", "notebook"]
PARAM_NAMES = ["path", "pattern", "command", "content", "oldString", "newString", "query", "limit",
               "offset", "description", "recursive", "timeout"]


def words(text, rng, nchars):
    """About nchars characters of the filler text, from a seeded line-aligned offset."""
    out, n = [], 0
    pos = rng.randrange(max(1, len(text) - 1))
    pos = text.rfind("\n", 0, pos) + 1
    while n < nchars:
        end = text.find("\n", pos)
        end = len(text) if end < 0 else end + 1
        out.append(text[pos:end])
        n += end - pos
        pos = end if end < len(text) else 0
    return "".join(out)[:nchars]


def make_tools(n, chars, rng, text):
    per = max(60, chars // max(n, 1) - 400)
    tools = []
    for i in range(n):
        name = TOOL_NAMES[i % len(TOOL_NAMES)] + ("" if i < len(TOOL_NAMES) else str(i))
        props = {}
        for p in rng.sample(PARAM_NAMES, rng.randint(3, 5)):
            props[p] = {"type": rng.choice(["string", "string", "integer", "boolean"]),
                        "description": " ".join(words(text, rng, 90).split())[:90]}
        tools.append({"type": "function", "function": {
            "name": name, "description": " ".join(words(text, rng, per).split())[:per],
            "parameters": {"type": "object", "properties": props, "required": sorted(props)[:2]}}})
    return tools


def call_msg(call_id, name, args, text=""):
    return {"role": "assistant", "content": text or None,
            "tool_calls": [{"id": call_id, "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)}}]}


def gen_trace(system_tokens=15000, subagents=6, turns=5, lead_turns=4, tool_result_tokens=400,
              out_tokens=80, think_ms=1500, tools=14, seed=1, text=None, cpt=4.0):
    """One lead agent; after its turn 1 a burst of `subagents` agents that share the lead's
    system prompt and tools; the lead's turn 2 waits for all of them (lead_turns >= 3)."""
    if lead_turns < 3 or turns < 1 or subagents < 1:
        raise ValueError("need lead_turns >= 3, turns >= 1, subagents >= 1")
    text = text if text is not None else read_text(os.path.join(HERE, "prompt.md"))
    rng = random.Random(seed)
    total = int(system_tokens * cpt)
    tool_defs = make_tools(tools, int(total * 0.25), rng, text)
    sys_chars = max(200, total - len(json.dumps(tool_defs)))
    head = "You are a coding agent in a terminal harness. Use the tools to inspect and change the repository.\n\n"
    body = []
    while sum(map(len, body)) < sys_chars:
        body.append(f"## Guidelines, part {len(body) + 1}\n" + words(text, rng, 3000) + "\n\n")
    system = {"role": "system", "content": (head + "".join(body))[:sys_chars]}
    rc = lambda: int(tool_result_tokens * cpt)
    oc = lambda: int(out_tokens * cpt)
    jit = lambda ms: max(0, int(ms * rng.uniform(0.5, 1.5)))

    def filler(n):
        return " ".join(words(text, rng, n).split())[:n]

    agents = []
    lead = {"id": "lead", "turns": []}
    lead["turns"].append({"append": [system, {"role": "user", "content": "Task: " + filler(300) + " Split the work across subagents."}],
                          "reply": call_msg("lead_c0", "read", {"path": filler(30), "note": filler(oc())}),
                          "max_tokens": out_tokens, "think_ms": 0})
    spawn_calls = [{"id": f"lead_spawn{i}", "type": "function",
                    "function": {"name": "task", "arguments": json.dumps({"description": f"subtask {i}", "prompt": filler(oc())})}}
                   for i in range(subagents)]
    lead["turns"].append({"append": [{"role": "tool", "tool_call_id": "lead_c0", "content": filler(rc())}],
                          "reply": {"role": "assistant", "content": None, "tool_calls": spawn_calls},
                          "max_tokens": out_tokens, "think_ms": jit(think_ms)})
    subs = [f"sub{i}" for i in range(subagents)]
    lead["turns"].append({"append": [{"role": "tool", "tool_call_id": c["id"], "content": filler(rc() // 2)} for c in spawn_calls],
                          "reply": call_msg("lead_c2", "read", {"path": filler(30), "note": filler(oc())}),
                          "max_tokens": out_tokens, "think_ms": 0,
                          "after": [f"{s}.{turns - 1}" for s in subs]})
    for k in range(3, lead_turns):
        final = k == lead_turns - 1
        lead["turns"].append({"append": [{"role": "tool", "tool_call_id": f"lead_c{k - 1}", "content": filler(rc())}],
                              "reply": ({"role": "assistant", "content": filler(oc())} if final else
                                        call_msg(f"lead_c{k}", "read", {"path": filler(30), "note": filler(oc())})),
                              "max_tokens": out_tokens, "think_ms": jit(think_ms)})
    agents.append(lead)
    for s in subs:
        a = {"id": s, "turns": []}
        task = f"Subtask {s[3:]}: " + filler(250) + f" Report back in a few lines. [{s}]"
        for k in range(turns):
            final = k == turns - 1
            t = {"append": ([system, {"role": "user", "content": task}] if k == 0 else
                            [{"role": "tool", "tool_call_id": f"{s}_c{k - 1}", "content": filler(rc())}]),
                 "reply": ({"role": "assistant", "content": filler(oc())} if final else
                           call_msg(f"{s}_c{k}", rng.choice(["read", "grep", "glob", "bash"]), {"path": filler(30), "note": filler(oc())})),
                 "max_tokens": out_tokens, "think_ms": jit(think_ms) if k else rng.randint(0, 300)}
            if k == 0:
                t["after"] = ["lead.1"]
            a["turns"].append(t)
        agents.append(a)
    trace = {"format": FORMAT, "tools": tool_defs, "agents": agents,
             "meta": {"generator": "agentbench gen", "seed": seed, "system_tokens": system_tokens,
                      "subagents": subagents, "turns": turns, "lead_turns": lead_turns,
                      "tool_result_tokens": tool_result_tokens, "out_tokens": out_tokens,
                      "think_ms": think_ms, "tools": tools, "chars_per_token": cpt}}
    validate(trace)
    return trace


# -------------------------------------------------------------------- converter

def load_log(path):
    files = ([os.path.join(path, f) for f in sorted(os.listdir(path)) if f.endswith(".json")]
             if os.path.isdir(path) else [path])
    recs = []
    for f in files:
        if f.endswith(".jsonl"):
            recs += [json.loads(l) for l in read_text(f).splitlines() if l.strip()]
        else:
            recs.append(read_json(f))
    out = []
    for i, r in enumerate(recs):
        body = r.get("body") or r.get("request") if "messages" not in r else r
        if not body or "messages" not in body:
            raise ValueError(f"record {i}: no chat request body")
        out.append({"t": r.get("t", 0.0) if "messages" not in r else 0.0,
                    "t_end": r.get("t_end") if "messages" not in r else None,
                    "agent": r.get("agent") if "messages" not in r else None, "body": body})
    return out


def convert_log(path):
    recs = load_log(path)
    t0 = min(r["t"] for r in recs)
    chains = []  # {"id", "turns", "last_msgs", "last_end"}
    for r in sorted(recs, key=lambda r: r["t"]):
        msgs = r["body"]["messages"]
        mt = r["body"].get("max_tokens") or r["body"].get("max_completion_tokens")
        hit = None
        for c in chains:
            n = len(c["last"])
            if (r["agent"] in (None, c["name"])) and len(msgs) > n and msgs[:n] == c["last"] \
                    and msgs[n].get("role") == "assistant":
                hit = c
                break
        if hit:
            hit["turns"][-1]["reply"] = msgs[len(hit["last"])]
            turn = {"append": msgs[len(hit["last"]) + 1:], "reply": None,
                    "think_ms": max(0, int(round((r["t"] - hit["end"]) * 1000)))}
        else:
            hit = {"name": r["agent"], "id": r["agent"] or f"agent{len(chains)}", "turns": [], "tools": r["body"].get("tools")}
            if any(c["id"] == hit["id"] for c in chains):
                hit["id"] += f"_{len(chains)}"
            hit["id"] = hit["id"].replace(".", "_")
            chains.append(hit)
            turn = {"append": msgs, "reply": None, "think_ms": max(0, int(round((r["t"] - t0) * 1000)))}
        if mt:
            turn["max_tokens"] = mt
        hit["turns"].append(turn)
        hit["last"], hit["end"] = msgs, (r["t_end"] if r["t_end"] is not None else r["t"])
    agents = []
    for c in chains:
        a = {"id": c["id"], "turns": c["turns"]}
        if c["tools"]:
            a["tools"] = c["tools"]
        agents.append(a)
    trace = {"format": FORMAT, "agents": agents,
             "meta": {"generator": "agentbench convert", "source": os.path.basename(path.rstrip("/")), "requests": len(recs)}}
    validate(trace)
    return trace


# -------------------------------------------------------------------------- CLI

def cmd_gen(a):
    cpt, note = a.chars_per_token, "given"
    if cpt is None and a.server:
        cpt = calibrate_cpt(a.server.rstrip("/"), server_model(a.server.rstrip("/")))
        note = "calibrated against " + a.server
    if cpt is None:
        cpt, note = 4.0, "default"
    text = read_text(a.text) if a.text else None
    tr = gen_trace(a.system_tokens, a.subagents, a.turns, a.lead_turns, a.tool_result_tokens,
                   a.out_tokens, a.think_ms, a.tools, a.seed, text, cpt)
    write_json(a.out, tr, separators=(",", ":"))
    n = sum(len(x["turns"]) for x in tr["agents"])
    print(f"wrote {a.out}: {len(tr['agents'])} agents, {n} requests, shared prefix about {a.system_tokens} tokens "
          f"(chars/token {cpt:.2f}, {note}; the run reports real token counts)")


def cmd_convert(a):
    tr = convert_log(a.log)
    write_json(a.out, tr, separators=(",", ":"))
    print(f"wrote {a.out}: {len(tr['agents'])} agents, {sum(len(x['turns']) for x in tr['agents'])} requests")


def cmd_run(a):
    base = a.url.rstrip("/")
    with open(a.trace, "rb") as f:
        raw = f.read()
    trace = json.loads(raw)
    model = a.model or server_model(base)
    r = Runner(base, trace, model, a.concurrency_cap, a.time_scale, a.live_replies, a.timeout, a.salt, not a.no_cache_prompt)
    recs, s = r.run()
    print_summary(a.label, s, recs)
    write_json(a.out, {"label": a.label, "url": base, "model": model, "trace": os.path.abspath(a.trace),
               "trace_sha256": hashlib.sha256(raw).hexdigest(), "trace_meta": trace.get("meta"),
               "options": {"concurrency_cap": a.concurrency_cap, "time_scale": a.time_scale,
                           "live_replies": a.live_replies, "timeout": a.timeout, "salt": a.salt,
                           "cache_prompt": not a.no_cache_prompt},
               "when": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": s, "requests": recs}, indent=1)
    print(f"wrote {a.out}")
    return 1 if s["errors"] else 0


ROWS = [("wall_s", "wall time (s)", ".2f"), ("gen_tok_s", "generated tok/s (session)", ".1f"),
        ("ttft_p50_s", "ttft p50 (s)", ".3f"), ("ttft_p95_s", "ttft p95 (s)", ".3f"),
        ("decode_tok_s_p50", "decode p50 (tok/s/stream)", ".1f"), ("prompt_tokens", "prompt tokens", "d"),
        ("prompt_tokens_evaluated", "prompt tokens evaluated", "d"), ("prefix_hit_rate", "prefix hit rate", ".3f"),
        ("peak_in_flight", "peak in flight", "d"), ("requests", "requests", "d"), ("errors", "errors", "d")]


def compare(files, out=sys.stdout):
    runs = [read_json(f) for f in files]
    ref = runs[0]
    w = max(14, *(len(r["label"]) for r in runs)) + 2
    p = lambda *x: print(*x, file=out)
    p(f"{'':28}" + "".join(f"{r['label']:>{w + 10}}" for r in runs))
    p("ratio = value / first run; wall time, ttft and prompt tokens evaluated: lower is better")
    for key, name, spec in ROWS:
        cells = []
        for r in runs:
            v, v0 = r["summary"].get(key), ref["summary"].get(key)
            c = fmt(v, spec)
            if r is not ref and v is not None and v0:
                c += f" ({v / v0:.2f}x)"
            cells.append(f"{c:>{w + 10}}")
        p(f"{name:28}" + "".join(cells))
    for r in runs[1:]:
        if r.get("trace_sha256") != ref.get("trace_sha256"):
            p(f"warning: {r['label']} used a different trace than {ref['label']}")
        if r["options"].get("live_replies") != ref["options"].get("live_replies") or \
                r["options"].get("time_scale") != ref["options"].get("time_scale"):
            p(f"warning: {r['label']} used different --live-replies/--time-scale than {ref['label']}")
        if r["summary"]["errors"]:
            p(f"warning: {r['label']} had {r['summary']['errors']} failed requests; its wall time is not comparable")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen", help="write a synthetic lead + subagents trace")
    g.add_argument("--out", required=True)
    g.add_argument("--system-tokens", type=int, default=15000, help="shared system prompt + tool schemas (approximate)")
    g.add_argument("--tools", type=int, default=14, help="number of generated tool schemas (about 25%% of the prefix)")
    g.add_argument("--subagents", type=int, default=6)
    g.add_argument("--turns", type=int, default=5, help="requests per subagent")
    g.add_argument("--lead-turns", type=int, default=4, help="requests by the lead (>= 3)")
    g.add_argument("--tool-result-tokens", type=int, default=400)
    g.add_argument("--out-tokens", type=int, default=80, help="max_tokens per request (tool calls are short)")
    g.add_argument("--think-ms", type=int, default=1500, help="mean tool-run time between a reply and the next request")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--text", help="filler text file (default bench/prompt.md)")
    g.add_argument("--chars-per-token", type=float, help="fix the ratio instead of calibrating")
    g.add_argument("--server", help="calibrate characters per token against this server (/tokenize or usage)")
    c = sub.add_parser("convert", help="request log (JSONL or directory of .json) -> trace")
    c.add_argument("log")
    c.add_argument("--out", required=True)
    r = sub.add_parser("run", help="replay a trace against a server")
    r.add_argument("url")
    r.add_argument("--trace", required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--concurrency-cap", type=int, default=0, help="max requests in flight (0 = unlimited)")
    r.add_argument("--time-scale", type=float, default=1.0, help="multiply every think_ms (0.1 = ten times faster)")
    r.add_argument("--live-replies", action="store_true", help="feed the server's own replies into later turns")
    r.add_argument("--timeout", type=float, default=600.0, help="seconds per request (no data, or total)")
    r.add_argument("--model", default="")
    r.add_argument("--salt", default="", help="tag put at the start of the first message, to defeat a warm cache")
    r.add_argument("--no-cache-prompt", action="store_true", help="send cache_prompt=false (llama-server)")
    k = sub.add_parser("compare", help="side by side, ratios against the first")
    k.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "gen":
        cmd_gen(a)
    elif a.cmd == "convert":
        cmd_convert(a)
    elif a.cmd == "run":
        return cmd_run(a)
    else:
        compare(a.files)
    return 0


if __name__ == "__main__":
    sys.exit(main())
