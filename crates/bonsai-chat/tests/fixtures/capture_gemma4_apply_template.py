#!/usr/bin/env python3
"""Capture Gemma 4 /apply-template cases from the reference llama-server.

Usage: python3 capture_gemma4_apply_template.py BASE_URL IN.json OUT.json

IN.json holds the existing cases (kept, first). The oracle runs with
`--jinja` and default kwargs (enable_thinking on) on the Gemma 4 GGUF, e.g.
llama-server -m gemma-4-12B-it-Q4_K_M.gguf -ngl 0 --jinja --port 8881.
Each new case records the request and either the prompt or the oracle error.
"""
import json, sys, urllib.request, urllib.error

BASE, IN, OUT = sys.argv[1:4]

def post(body):
    r = urllib.request.Request(BASE + "/apply-template", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    try:
        return {"prompt": json.load(urllib.request.urlopen(r, timeout=60))["prompt"]}
    except urllib.error.HTTPError as e:
        return {"error": json.load(e)["error"]["message"]}

W = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name, e.g. \"Paris\""},
     "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}, "days": {"type": "integer", "minimum": 1, "maximum": 7}},
     "required": ["city"]}}}
BASH = {"type": "function", "function": {"name": "bash", "description": "Run a shell command.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"}, "timeout": {"type": "number", "description": "seconds"},
            "env": {"type": "object", "properties": {"PATH": {"type": "string"}}, "required": ["PATH"]},
            "flags": {"type": "array", "items": {"type": "string"}},
            "opt": {"type": ["integer", "null"], "nullable": True}},
            "required": ["command"]}}}
NOW = {"type": "function", "function": {"name": "now", "description": "Current time.", "parameters": {"type": "object", "properties": {}}}}
NOPARAMS = {"type": "function", "function": {"name": "ping", "description": "Ping."}}
U = {"role": "user", "content": "Weather in Paris?"}
TC1 = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 2}"}}
TC2 = {"id": "c2", "type": "function", "function": {"name": "now", "arguments": "{}"}}
R1 = {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 21, \"sky\": \"clear\"}"}
R2 = {"role": "tool", "tool_call_id": "c2", "content": "12:00"}

cases = [
    {"messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": False}},
    {"messages": [{"role": "user", "content": "Hello"}], "reasoning_effort": "none"},
    {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": False}},
    {"messages": [{"role": "developer", "content": "  Dev rules.  "}, {"role": "user", "content": "  padded  "}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}]}]},
    {"messages": [{"role": "system", "content": [{"type": "text", "text": "sys a"}, {"type": "text", "text": "sys b"}]}, {"role": "user", "content": "q"}]},
    {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "<|channel>thought\nsecret<channel|>Visible answer"}, {"role": "user", "content": "next"}]},
    {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "reasoning_content": "think 1", "content": "A1"}, {"role": "user", "content": "Q2"}, {"role": "assistant", "reasoning_content": "think 2", "content": "A2"}]},
    {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "reasoning_content": "partial thought", "content": "Partial ans"}]},
    {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "reasoning_content": "only reasoning so far"}]},
    {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Prefill"}], "continue_final_message": True, "add_generation_prompt": False},
    {"messages": [{"role": "user", "content": "Hello"}], "add_generation_prompt": False},
    {"messages": [U], "tools": [W, BASH, NOW, NOPARAMS]},
    {"messages": [U], "tools": [W], "chat_template_kwargs": {"enable_thinking": False}},
    {"messages": [U], "tools": [W], "tool_choice": "none"},
    {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [TC1]}, R1], "tools": [W]},
    {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [TC1]}, R1], "tools": [W], "chat_template_kwargs": {"enable_thinking": False}},
    {"messages": [U, {"role": "assistant", "content": "Let me check.", "tool_calls": [TC1]}, R1], "tools": [W]},
    {"messages": [U, {"role": "assistant", "reasoning_content": "need weather", "content": "", "tool_calls": [TC1, TC2]}, R1, R2], "tools": [W, NOW]},
    {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [TC1]}, R1, {"role": "assistant", "content": "It is 21 and clear."}, {"role": "user", "content": "Thanks! And tomorrow?"}], "tools": [W]},
    {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [TC1]}, R1, {"role": "assistant", "content": "It is 21 and clear."}, {"role": "user", "content": "Thanks"}], "tools": [W], "chat_template_kwargs": {"preserve_reasoning": True}},
    {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [TC1]}], "tools": [W]},
    {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [{"id": "x", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"ls -la\", \"timeout\": 1.5, \"env\": {\"PATH\": \"/bin\"}, \"flags\": [\"-a\", \"-b\"], \"opt\": null, \"ok\": true}"}}]}, {"role": "tool", "tool_call_id": "x", "content": "total 0"}], "tools": [BASH]},
    {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [TC1]}, {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "sunny"}, {"type": "text", "text": " and warm"}]}], "tools": [W]},
    {"messages": [{"role": "user", "content": "Ünïcödé ✓ 日本語 🙂\n\nmulti\nline"}]},
    {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "assistant", "content": "c"}]},
    {"messages": [{"role": "system", "content": "only system"}]},
    {"messages": []},
]

old = json.load(open(IN))
out = old + [dict(request=c, **post(c)) for c in cases]
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
print(len(out), "cases;", sum(1 for c in out if "error" in c), "errors")
