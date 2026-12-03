#!/usr/bin/env python3
# usage: dump_vocab.py <model.gguf> <out.btok>
# Extract tokenizer metadata from a GGUF (manual header parse) into the
# decodrs-tok dump format "BTOKDUMP1" (see crates/decodrs-tok/src/dump.rs).
import struct, sys
src, dst = sys.argv[1], sys.argv[2]
f = open(src, 'rb')
def rd(fmt):
    return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
def rstr():
    n = rd('Q'); return f.read(n)
SZ = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def rval(t):
    if t in SZ: return rd(SZ[t])
    if t == 8: return rstr()
    if t == 9:
        at = rd('I'); n = rd('Q')
        return [rval(at) for _ in range(n)]
    raise Exception(t)
assert f.read(4) == b'GGUF'
ver = rd('I'); nt = rd('Q'); nkv = rd('Q')
kv = {}
for _ in range(nkv):
    k = rstr().decode(); t = rd('I'); v = rval(t)
    if k.startswith('tokenizer.') and k != 'tokenizer.chat_template':
        kv[k] = v
out = open(dst, 'wb')
def wb(b): out.write(struct.pack('<I', len(b))); out.write(b)
out.write(b'BTOKDUMP1\n')
wb(kv['tokenizer.ggml.model']); wb(kv.get('tokenizer.ggml.pre', b''))
toks = kv['tokenizer.ggml.tokens']
out.write(struct.pack('<I', len(toks)))
for t in toks: wb(t)
tt = kv.get('tokenizer.ggml.token_type', [])
out.write(struct.pack('<I', len(tt)))
out.write(struct.pack('<%di' % len(tt), *tt))
mg = kv.get('tokenizer.ggml.merges', [])
out.write(struct.pack('<I', len(mg)))
for m in mg: wb(m)
ids = ['bos','eos','eot','eom','unk','sep','padding','mask','fim_pre','fim_suf','fim_mid','fim_pad','fim_rep','fim_sep']
for name in ids:
    v = kv.get('tokenizer.ggml.%s_token_id' % name)
    out.write(struct.pack('<q', -1 if v is None else v))
ab = kv.get('tokenizer.ggml.add_bos_token')
out.write(struct.pack('<b', -1 if ab is None else int(ab)))
print({k: (v if not isinstance(v, list) else len(v)) for k, v in kv.items()})
