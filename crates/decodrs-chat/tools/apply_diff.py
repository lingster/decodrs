#!/usr/bin/env python3
"""Diff `applytpl` (this crate's example) against the reference /apply-template on extra cases.
usage: apply_diff.py APPLYTPL_BIN TEMPLATE.jinja [ORACLE_URL]"""
import json, subprocess, sys, urllib.request, urllib.error
bin_, tmpl = sys.argv[1:3]
url = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8090"
U = {"role": "user", "content": "hi"}
TOOLS = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "integer", "description": "é<>&'"}}, "required": ["a"]}}},
         {"type": "function", "function": {"name": "g", "parameters": {"type": "object", "properties": {}}}}]
TC = lambda i, n, a: {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
cases = {
 "parts": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}],
 "developer": [{"role": "developer", "content": "dev"}, U],
 "sys_after_user": [U, {"role": "system", "content": "late"}, U],
 "tool_by_id": [U, {"role": "assistant", "content": None, "tool_calls": [TC("c1", "f", "{\"b\":\"x\",\"a\":1}")]}, {"role": "tool", "tool_call_id": "c1", "content": "res"}],
 "tool_named": [U, {"role": "assistant", "content": "t", "tool_calls": [TC("c1", "f", "{}")]}, {"role": "tool", "name": "f", "content": "res"}],
 "parallel": [U, {"role": "assistant", "content": "", "tool_calls": [TC("c1", "f", "{\"z\":[1,2,{\"k\":null}],\"a\":\"\\u00e9\\n\\\"q\\\"\",\"m\":1.5,\"t\":true}"), TC("c2", "g", "{}")]}, {"role": "tool", "tool_call_id": "c1", "content": "r1"}, {"role": "tool", "tool_call_id": "c2", "content": "r2"}],
 "assist_reason_tools": [U, {"role": "assistant", "reasoning_content": "think", "content": "", "tool_calls": [TC("c1", "g", "")]}],
 "assist_name": [U, {"role": "assistant", "name": "bot", "content": "x"}],
 "unicode": [{"role": "user", "content": "日本語 é \U0001f600 <|end_message|> {{ x }} {% y %}"}],
 "empty_content": [{"role": "user", "content": ""}],
 "assist_last": [U, {"role": "assistant", "content": "Par"}],
 "assist_last_reason": [U, {"role": "assistant", "reasoning_content": "hm", "content": ""}],
 "assist_last_both": [U, {"role": "assistant", "reasoning_content": "hm", "content": "ans"}],
 "bad_role": [{"role": "narrator", "content": "x"}],
}
reqs = {n: {"messages": m} for n, m in cases.items()}
for n, m in list(cases.items())[:10]:
    reqs[n + "+tools"] = {"messages": m, "tools": TOOLS}
reqs["tools_choice_none"] = {"messages": [U], "tools": TOOLS, "tool_choice": "none"}
reqs["cont_reasoning"] = {"messages": [U, {"role": "assistant", "reasoning_content": "hm", "content": ""}], "continue_final_message": "reasoning_content", "add_generation_prompt": False}
reqs["cont_content"] = {"messages": [U, {"role": "assistant", "reasoning_content": "hm", "content": "ans"}], "continue_final_message": "content", "add_generation_prompt": False}
reqs["no_gen"] = {"messages": [U], "add_generation_prompt": False}
reqs["kwargs_effort"] = {"messages": [U], "chat_template_kwargs": {"reasoning_effort": "low"}}
reqs["effort_bogus"] = {"messages": [U], "reasoning_effort": "ultra"}
reqs["effort_xhigh"] = {"messages": [U], "reasoning_effort": "xhigh"}
names = list(reqs)
mine = subprocess.run([bin_, tmpl], input="\n".join(json.dumps(reqs[n]) for n in names) + "\n", capture_output=True, text=True).stdout.splitlines()
bad = 0
for n, m in zip(names, mine):
    m = json.loads(m)
    try:
        r = urllib.request.Request(url + "/apply-template", data=json.dumps(reqs[n]).encode(), headers={"Content-Type": "application/json"})
        ref = {"prompt": json.load(urllib.request.urlopen(r, timeout=60))["prompt"]}
    except urllib.error.HTTPError as e:
        ref = {"error": json.loads(e.read())["error"]["message"]}
    same = ("prompt" in m and "prompt" in ref and m["prompt"] == ref["prompt"]) or ("error" in m and "error" in ref)
    if not same:
        bad += 1
        print("DIFF", n, "\n mine:", json.dumps(m)[:600], "\n ref: ", json.dumps(ref)[:600])
    elif "error" in m:
        print("both error:", n, "|", m["error"][:70], "|", ref["error"][:70])
print(f"{len(names)} cases, {bad} differ")
