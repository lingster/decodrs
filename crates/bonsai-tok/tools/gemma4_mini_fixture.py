#!/usr/bin/env python3
"""Build the committed Gemma 4 mini tokenizer fixture.

usage: gemma4_mini_fixture.py <gemma-4.gguf> <tokenize.json> <out.json> [n_cases]
  (run with gguf-py importable, e.g.
   PYTHONPATH=llama.cpp/gguf-py uv run --no-project --with numpy --with pyyaml python ...)

Picks a spread of oracle cases from the full `tokenize.json` (captured from the
reference llama-server) and keeps only the part of the 262k vocab / 515k merges
those texts can reach: every token and merge whose text occurs as a substring
of a case text after space escaping (" " -> U+2581), plus all CONTROL /
USER_DEFINED / BYTE tokens and the EOG-candidate texts. BPE on a word can only
ever produce substrings of that word, so the subset tokenizes the selected
cases exactly like the full vocab (token ids and merge order are preserved).
"""
import json, sys
from gguf import GGUFReader

gguf, cases_path, out_path = sys.argv[1:4]
n_cases = int(sys.argv[4]) if len(sys.argv) > 4 else 60

r = GGUFReader(gguf)
f = r.fields
toks = f['tokenizer.ggml.tokens'].contents()
types = f['tokenizer.ggml.token_type'].contents()
merges = f['tokenizer.ggml.merges'].contents()

cases = json.load(open(cases_path))
# always keep the special-token / whitespace probes appended by capture.py
probes = {"<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n", "<bos>x<eos>",
          "<|turn>user\nHi<turn|>\n<|turn>model\n", "<|tool_call>call:f{}<tool_call|>",
          "<unused5> <mask> [multimodal]", "▁▁ already ▁ metaspace", "a  b   c    d\n\n\n\te"}
picked = [c for c in cases if c['text'] in probes]
short = [c for c in cases if len(c['text']) <= 160 and c['text'] not in probes]
step = max(1, len(short) // max(1, n_cases - len(picked)))
picked += short[::step][: max(0, n_cases - len(picked))]

hay = "\x00".join(c['text'].replace(' ', '▁') for c in picked)
keep = {}
for i, (t, ty) in enumerate(zip(toks, types)):
    if ty != 1 or t in hay or t in ("</s>",):
        keep[i] = [t, ty]
sub_merges = [m for m in merges if m.replace(' ', '', 1) in hay]

meta = {k: f[k].contents() for k in f
        if k.startswith('tokenizer.ggml.') and k.endswith('_token_id')}
out = {
    "about": "Gemma 4 vocab subset + oracle /tokenize cases; built by tools/gemma4_mini_fixture.py",
    "model": f['tokenizer.ggml.model'].contents(),
    "n_vocab": len(toks),
    "bos_id": meta.get('tokenizer.ggml.bos_token_id'),
    "eos_id": meta.get('tokenizer.ggml.eos_token_id'),
    "add_bos": bool(f['tokenizer.ggml.add_bos_token'].contents()) if 'tokenizer.ggml.add_bos_token' in f else None,
    "tokens": {str(i): v for i, v in keep.items()},
    "merges": sub_merges,
    "cases": [{"text": c['text'], "parse_special": c['parse_special'], "ids": c['ids']} for c in picked],
}
json.dump(out, open(out_path, 'w'), ensure_ascii=False, separators=(',', ':'))
print(len(picked), "cases,", len(keep), "tokens,", len(sub_merges), "merges")
