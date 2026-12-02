#!/usr/bin/env python3
# usage: gemma4_detok_capture.py OUT.json   (reference llama-server with the Gemma 4 GGUF on 127.0.0.1:8881)
# Captures /detokenize for single ids (all low ids, a random sample, the top range) and for
# id sequences from the oracle tokenize.json, for tests/gemma4_fixture.rs::gemma4_detokenize_oracle.
import json, random, urllib.request, sys
U="http://127.0.0.1:8881"
def post(p,b):
    r=urllib.request.Request(U+p, json.dumps(b).encode(), {"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))
random.seed(7)
ids = list(range(0, 600)) + random.sample(range(600, 262144), 3000) + list(range(255990, 256010)) + list(range(258870, 262144, 37))
out=[]
for i in ids:
    out.append({"ids":[i], "content": post("/detokenize", {"tokens":[i]})["content"]})
cases=json.load(open('/home/ling/workarea/models/gemma-fixtures/tokenize.json'))
for c in random.sample(cases, 150):
    out.append({"ids": c["ids"], "content": post("/detokenize", {"tokens": c["ids"]})["content"]})
# clean_spaces-sensitive sequences
for t in ["Hello , world . Is it ? Yes ! I 'm here , he 's ok , we 're , they 've , don 't , I 'd , we 'll", " ' quoted ' ", "a ' b"]:
    ids=post("/tokenize", {"content": t, "add_special": False})["tokens"]
    out.append({"ids": ids, "content": post("/detokenize", {"tokens": ids})["content"]})
json.dump(out, open(sys.argv[1],"w"), ensure_ascii=False)
print(len(out))
