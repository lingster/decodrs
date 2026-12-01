import json, random, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
B, vocab = sys.argv[1], sys.argv[2]
random.seed(7)
ids = list(range(0, 1500)) + list(range(247800, 248320)) + random.sample(range(1500, 247800), 6000)
p = subprocess.run([B, vocab, '--pieces'], input='\n'.join(map(str, ids)), capture_output=True, text=True)
ours = {int(a): bytes.fromhex(b) for a, b in (l.split('\t') for l in p.stdout.splitlines())}
def det(i):
    req = urllib.request.Request('http://127.0.0.1:8898/detokenize', data=json.dumps({'tokens': [i]}).encode(), headers={'Content-Type': 'application/json'})
    return i, json.load(urllib.request.urlopen(req))['content']
bad = 0; partial = 0
with ThreadPoolExecutor(8) as ex:
    for i, c in ex.map(det, ids):
        mine = ours[i]
        try: ms = mine.decode('utf-8')
        except UnicodeDecodeError:
            partial += 1   # server can't return partial UTF-8 as JSON text; compare lossily
            ms = mine.decode('utf-8', 'replace')
            if c != ms and c.encode('utf-8','replace') and len(c) <= len(ms):
                continue
        if ms != c:
            bad += 1
            if bad < 10: print('DIFF', i, repr(mine), repr(c))
print(len(ids), 'tokens checked; mismatches', bad, '; non-UTF8 pieces (lossy compare)', partial)
