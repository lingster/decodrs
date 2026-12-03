#!/usr/bin/env python3
"""Capture /apply-template outputs from the reference llama-server (the oracle).

Usage: python3 capture_apply_template.py [base_url] > apply_template_cases.json

The oracle must run with `--jinja --reasoning-effort medium` (the server
default kwargs are part of what is being captured). Each case records the
request body, and either the rendered prompt or the error the oracle returned.
"""
import json
import sys
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8898"

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. \"Paris\""},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                "days": {"type": "integer", "minimum": 1, "maximum": 7},
            },
            "required": ["city"],
        },
    },
}
BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command. Output <= 30000 chars & ünïcödé ✓.",
        "parameters": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "number", "description": "Timeout in ms, default 1.5e5"},
                "env": {"type": "object", "additionalProperties": {"type": "string"}},
                "flags": {"type": "array", "items": {"type": "boolean"}},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
}
NOARGS = {"type": "function", "function": {"name": "now", "parameters": {"type": "object", "properties": {}}}}

U = lambda s: {"role": "user", "content": s}
S = lambda s: {"role": "system", "content": s}
A = lambda s: {"role": "assistant", "content": s}

TC_TURN = [
    S("You are a coding agent."),
    U("What's the weather in Paris and list files?"),
    {
        "role": "assistant",
        "content": None,
        "reasoning_content": "I should call two tools.",
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 3}"}},
            {"id": "call_2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls -la\\nwc -l *\",\"timeout\":1000.5,\"env\":{\"A\":\"b\"},\"flags\":[true,false]}"}},
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 21, \"sky\": \"clear\"}"},
    {"role": "tool", "tool_call_id": "call_2", "content": "file1\nfile2"},
]

CASES = {
    "plain": {"messages": [U("Hello!")]},
    "system": {"messages": [S("You are a helpful assistant."), U("Hi")]},
    "system_empty": {"messages": [S("   "), U("Hi")]},
    "multi_turn": {"messages": [U("Hi"), A("Hello! How can I help?"), U("Tell me a joke.")]},
    "multi_turn_system": {"messages": [S("Be terse."), U("Hi"), A("Hello."), U("2+2?"), A("4"), U("And 3+3?")]},
    "tools": {"messages": [U("Weather in Paris?")], "tools": [WEATHER]},
    "tools_system": {"messages": [S("You are opencode."), U("list files")], "tools": [WEATHER, BASH, NOARGS]},
    "tool_calls_and_results": {"messages": TC_TURN, "tools": [WEATHER, BASH]},
    "tool_calls_then_answer": {
        "messages": TC_TURN + [{"role": "assistant", "content": "It is 21C and clear. Files: file1, file2."}, U("thanks")],
        "tools": [WEATHER, BASH],
    },
    "tool_call_with_content": {
        "messages": [
            U("weather?"),
            {"role": "assistant", "content": "Let me check.", "tool_calls": [
                {"id": "x", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}}]},
            {"role": "tool", "tool_call_id": "x", "content": "sunny"},
        ],
        "tools": [WEATHER],
    },
    "tool_call_noargs": {
        "messages": [
            U("time?"),
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "n", "type": "function", "function": {"name": "now", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "n", "content": "12:00"},
        ],
        "tools": [NOARGS],
    },
    "reasoning_content": {
        "messages": [U("Hi"), {"role": "assistant", "content": "Hello!", "reasoning_content": "  The user greets me.\n"}, U("Bye")],
    },
    "reasoning_content_after_last_query": {
        "messages": TC_TURN[:2] + [
            {"role": "assistant", "content": "", "reasoning_content": "thinking step",
             "tool_calls": [{"id": "c", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}}]},
            {"role": "tool", "tool_call_id": "c", "content": "cold"},
        ],
        "tools": [WEATHER, BASH],
    },
    "content_parts": {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "Sys part 1"}, {"type": "text", "text": "Sys part 2"}]},
            {"role": "user", "content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": "world"}]},
        ]
    },
    "content_parts_tool": {
        "messages": [
            U("go"),
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "q", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"pwd\"}"}}]},
            {"role": "tool", "tool_call_id": "q", "content": [{"type": "text", "text": "/home"}, {"type": "text", "text": "ok"}]},
        ],
        "tools": [BASH],
    },
    "effort_low": {"messages": [U("Hi")], "reasoning_effort": "low"},
    "effort_xhigh_system": {"messages": [S("Sys."), U("Hi")], "reasoning_effort": "xhigh"},
    "effort_xhigh_tools": {"messages": [U("Hi")], "tools": [WEATHER], "reasoning_effort": "xhigh"},
    "effort_none": {"messages": [S("Sys."), U("Hi")], "reasoning_effort": "none"},
    "kwargs_no_thinking": {"messages": [U("Hi")], "chat_template_kwargs": {"enable_thinking": False}},
    "kwargs_effort_low": {"messages": [U("Hi")], "chat_template_kwargs": {"reasoning_effort": "low"}},
    "kwargs_preserve_thinking_false": {
        "messages": [U("Hi"), {"role": "assistant", "content": "Hello!", "reasoning_content": "greet"}, U("Bye")],
        "chat_template_kwargs": {"preserve_thinking": False},
    },
    "developer_role": {"messages": [{"role": "developer", "content": "Dev rules."}, U("Hi")]},
    "unicode_and_specials": {"messages": [U("Ünïcödé ✓ 日本語 \"quotes\" \\ back <tag> & tab\there")], "tools": [BASH]},
    "whitespace_content": {"messages": [U("  padded  \n\n"), A("\n answer \n"), U("\tnext\t")]},
    "prefill_assistant": {"messages": [U("Hi"), A("Sure, here")]},
    "tool_choice_none": {"messages": [U("Hi")], "tools": [WEATHER], "tool_choice": "none"},
    "tool_arg_types": {
        "messages": [
            U("do"),
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"echo \\\"hi\\\" > f\",\"timeout\":5,\"flags\":[],\"env\":{},\"nul\":null,\"f\":0.1,\"u\":\"é✓\"}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": ""},
        ],
        "tools": [BASH],
    },
    "add_generation_prompt_false": {"messages": [U("Hi"), A("Hey")], "add_generation_prompt": False},
}


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"error": json.loads(e.read())}


# A real request captured from opencode (system prompt + its full tool list).
import os
_oc = os.path.join(os.path.dirname(os.path.abspath(__file__)), "opencode_request.json")
if os.path.exists(_oc):
    CASES["opencode_real"] = json.load(open(_oc))

out = []
for name, body in CASES.items():
    res = post("/apply-template", body)
    case = {"name": name, "request": body}
    if "prompt" in res:
        case["prompt"] = res["prompt"]
    else:
        case["error"] = res.get("error")
    out.append(case)
json.dump(out, sys.stdout, indent=1, ensure_ascii=False)
print()
