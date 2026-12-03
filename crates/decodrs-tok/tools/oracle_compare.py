import json, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
corpus, ours_path = sys.argv[1], sys.argv[2]
URL = os.environ.get('ORACLE_URL', 'http://127.0.0.1:8898')
def post(ep, body):
    req = urllib.request.Request(URL + ep, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=120))
ours = {}
for line in open(ours_path, encoding='utf-8'):
    name, ps, rt, ids = line.rstrip('\n').split('\t')
    ours[(name, int(ps))] = ([int(x) for x in ids.split()] if ids else [], rt == '1')
def check(key):
    name, ps = key
    text = open(os.path.join(corpus, name + '.txt'), encoding='utf-8', newline='').read()
    ref = post('/tokenize', {'content': text, 'parse_special': bool(ps)})['tokens']
    mine, rt = ours[key]
    det_ok = True
    if ps == 1:
        det = post('/detokenize', {'tokens': mine})['content']
        det_ok = det == text
    return key, ref == mine, ref, mine, rt, det_ok, len(text.encode())
bad = 0; nbytes = 0; rt_bad = []; det_bad = []
with ThreadPoolExecutor(4) as ex:
    for key, ok, ref, mine, rt, det_ok, nb in ex.map(check, sorted(ours)):
        nbytes += nb
        if not rt: rt_bad.append(key)
        if not det_ok: det_bad.append(key)
        if not ok:
            bad += 1
            i = next((j for j in range(min(len(ref), len(mine))) if ref[j] != mine[j]), min(len(ref), len(mine)))
            print('MISMATCH', key, 'at', i, 'ref', ref[max(0,i-3):i+5], 'ours', mine[max(0,i-3):i+5])
print(f'compared {len(ours)} requests, {nbytes} bytes; mismatches={bad}; decode-roundtrip failures={len(rt_bad)} {rt_bad[:5]}; server-detokenize(our ids)!=text: {len(det_bad)} {det_bad[:5]}')
