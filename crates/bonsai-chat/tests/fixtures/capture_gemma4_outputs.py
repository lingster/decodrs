#!/usr/bin/env python3
"""Capture real Gemma 4 chat outputs from the reference llama-server (CPU is fine).

Usage: python3 capture_gemma4_outputs.py OUT.json [case ...]

For each request (greedy, temperature 0): the /apply-template prompt, the raw
generated text (concatenated logprobs token pieces, special tokens included),
the parsed message of /v1/chat/completions, and the deltas of the same request
streamed (cache_prompt off on both so the two greedy runs match; logprobs of a
stream do not cover every token, so they cannot give the raw text). Server: llama-server -m gemma-4-12B-it-Q4_K_M.gguf -ngl 0 --jinja --port 8881
"""
import json, sys, urllib.request, time
U = "http://127.0.0.1:8881"
def post(p, b):
    r = urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))
W = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
BASH = {"type": "function", "function": {"name": "bash", "description": "Run a shell command.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}, "env": {"type": "object"}, "flags": {"type": "array", "items": {"type": "string"}}}, "required": ["command"]}}}
off = {"enable_thinking": False}
U1 = {"role": "user", "content": "Weather in Paris?"}
TC = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}
R = {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 21, \"sky\": \"clear\"}"}
cases = {
 "think_math": {"messages": [{"role": "user", "content": "What is 17*23? Answer in one short sentence."}], "max_tokens": 300},
 "nothink_math": {"messages": [{"role": "user", "content": "What is 17*23? Answer in one short sentence."}], "chat_template_kwargs": off, "max_tokens": 60},
 "tool_nothink": {"messages": [U1], "tools": [W], "chat_template_kwargs": off, "max_tokens": 60},
 "tool_think": {"messages": [U1], "tools": [W], "max_tokens": 400},
 "tool_parallel": {"messages": [{"role": "user", "content": "Get the weather in Paris and in London (call the tool for both)."}], "tools": [W], "chat_template_kwargs": off, "max_tokens": 100},
 "tool_bash": {"messages": [{"role": "user", "content": "Use bash to list /tmp with flags -l and -a, timeout 2.5 seconds, env HOME=/root."}], "tools": [BASH], "chat_template_kwargs": off, "max_tokens": 120},
 "after_tool_think": {"messages": [U1, {"role": "assistant", "content": "", "tool_calls": [TC]}, R], "tools": [W], "max_tokens": 300},
 "after_tool_nothink": {"messages": [U1, {"role": "assistant", "content": "", "tool_calls": [TC]}, R], "tools": [W], "chat_template_kwargs": off, "max_tokens": 80},
 "fmt_none_think": {"messages": [{"role": "user", "content": "Say hi in three words."}], "reasoning_format": "none", "max_tokens": 200},
 "fmt_none_nothink": {"messages": [{"role": "user", "content": "Say hi in three words."}], "reasoning_format": "none", "chat_template_kwargs": off, "max_tokens": 40},
 "trunc_think": {"messages": [{"role": "user", "content": "Explain photosynthesis."}], "max_tokens": 25},
}
only = sys.argv[2:] 
out = {}
for name, req in cases.items():
    if only and name not in only: continue
    t = time.time()
    req = dict(req, temperature=0, seed=1, cache_prompt=False)
    prompt = post("/apply-template", req)["prompt"]
    chat = post("/v1/chat/completions", dict(req, logprobs=True))
    lp = chat["choices"][0]["logprobs"]["content"]
    raw = "".join(t["token"] for t in lp)
    # streamed deltas of the same request
    r = urllib.request.Request(U + "/v1/chat/completions", json.dumps(dict(req, stream=True)).encode(), {"Content-Type": "application/json"})
    deltas = []
    for line in urllib.request.urlopen(r, timeout=3600):
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            ch = json.loads(line[6:])["choices"]
            if ch:
                deltas.append(ch[0].get("delta", {}))
    out[name] = {"request": req, "prompt": prompt, "raw": raw, "ids": [t["id"] for t in lp], "message": chat["choices"][0]["message"], "finish_reason": chat["choices"][0]["finish_reason"], "stream_deltas": deltas}
    print(name, round(time.time() - t), "s", repr(raw[:300]), json.dumps(chat["choices"][0]["message"])[:400], flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
