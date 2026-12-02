#!/usr/bin/env python3
"""Read a GGUF and report what bonsai-rs would need in order to run it.

usage: gguf_inspect.py MODEL.gguf [--json OUT.json] [--bandwidth GB_PER_S] [--vram GIB]

Standard library only. Prints: architecture and hyper-parameters, tokenizer,
the weight formats (with bytes and bits per weight measured from the file,
not from a table), the per-layer tensor layout, a gap list against what
bonsai-rs implements today, and a decode-speed ceiling from memory bandwidth.

--bandwidth is the card's measured DRAM read rate (RTX 3080: 673, the value
`bonsai-gpu`'s `bench ceiling` printed). Measure it on the target card.
"""
import json, re, struct, sys
from collections import Counter, defaultdict

TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
    22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
    29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 143: "PTQ1_0",
}
# What bonsai-rs can run on the device today (crates/bonsai-gpu/src/lib.rs).
DEVICE_MATRIX_TUNED = {"PTQ1_0"}            # linear_ptq1_0: decode and prefill kernels, tuned
DEVICE_MATRIX_UNTUNED = {"F32", "F16", "BF16"}  # linear_dense: correct, never a hot path
DEVICE_DRAFT_ONLY = {"Q6_K"}                # q6_matvec*: one to eight columns, draft head only
HOST_DEQUANT = {"F32", "F16", "BF16", "PTQ1_0", "Q8_0", "Q4_K", "Q6_K"}  # bonsai-gguf quant.rs
ARCH_IMPLEMENTED = {"qwen35"}

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class R:
    def __init__(self, f):
        self.f = f

    def get(self, fmt):
        n = struct.calcsize(fmt)
        return struct.unpack(fmt, self.f.read(n))[0]

    def string(self):
        n = self.get("<Q")
        return self.f.read(n).decode("utf-8", "replace")

    def value(self, t):
        if t in SCALAR:
            return self.get(SCALAR[t])
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.get("<I"), self.get("<Q")
            if et in SCALAR:
                fmt = SCALAR[et]
                size = struct.calcsize(fmt)
                keep = min(n, 64)
                head = [struct.unpack(fmt, self.f.read(size))[0] for _ in range(keep)]
                self.f.seek((n - keep) * size, 1)
                return {"array": TYPE_NAMES_META.get(et, et), "len": n, "head": head}
            head = []
            for i in range(n):
                v = self.value(et)
                if i < 8:
                    head.append(v)
            return {"array": TYPE_NAMES_META.get(et, et), "len": n, "head": head}
        raise SystemExit(f"unknown GGUF metadata type {t}")


TYPE_NAMES_META = {0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32", 6: "f32", 7: "bool", 8: "str", 10: "u64", 11: "i64", 12: "f64"}


def read(path):
    with open(path, "rb") as f:
        r = R(f)
        if f.read(4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        version = r.get("<I")
        if version < 2:
            raise SystemExit(f"GGUF version {version} is not supported")
        n_tensors, n_kv = r.get("<Q"), r.get("<Q")
        meta = {}
        for _ in range(n_kv):
            k = r.string()
            meta[k] = r.value(r.get("<I"))
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.get("<I")
            dims = [r.get("<Q") for _ in range(nd)]
            tensors.append({"name": name, "dims": dims, "type": r.get("<I"), "offset": r.get("<Q")})
        align = meta.get("general.alignment", 32)
        data_start = (f.tell() + align - 1) // align * align
        f.seek(0, 2)
        data_len = f.tell() - data_start
    order = sorted(range(len(tensors)), key=lambda i: tensors[i]["offset"])
    for j, i in enumerate(order):
        end = tensors[order[j + 1]]["offset"] if j + 1 < len(order) else data_len
        t = tensors[i]
        t["bytes"] = end - t["offset"]  # includes alignment padding (< 32 bytes)
        n = 1
        for d in t["dims"]:
            n *= d
        t["elements"] = n
        t["type_name"] = TYPE_NAMES.get(t["type"], f"type{t['type']}")
    return version, meta, tensors


def main():
    args = sys.argv[1:]
    if not args or args[0].startswith("-"):
        raise SystemExit(__doc__)
    path = args[0]
    opt = lambda k, d: type(d)(args[args.index(k) + 1]) if k in args else d
    bandwidth, vram, out = opt("--bandwidth", 673.0), opt("--vram", 10.0), opt("--json", "")

    version, meta, tensors = read(path)
    arch = meta.get("general.architecture", "?")
    print(f"file      {path}\nGGUF v{version}, {len(tensors)} tensors")
    print(f"name      {meta.get('general.name', '?')}")
    print(f"arch      {arch}")
    print("\n== hyper-parameters ==")
    for k, v in meta.items():
        if k.startswith(arch + "."):
            print(f"  {k} = {v if not isinstance(v, dict) else str(v['head'][:16]) + ' (len ' + str(v['len']) + ')'}")
    print("\n== tokenizer ==")
    for k in ("tokenizer.ggml.model", "tokenizer.ggml.pre"):
        print(f"  {k} = {meta.get(k)}")
    vocab = meta.get("tokenizer.ggml.tokens")
    print(f"  vocabulary = {vocab['len'] if vocab else '?'} tokens")
    tmpl = meta.get("tokenizer.chat_template")
    print(f"  chat template = {'present, ' + str(len(tmpl)) + ' chars' if tmpl else 'absent'}")
    extra = sorted({k.split('.')[0] for k in meta} - {arch, "general", "tokenizer"})
    if extra:
        print(f"\n== other metadata namespaces (model-specific behaviour often hides here) ==\n  {', '.join(extra)}")

    # weight formats: 2-D tensors are matrices, everything else is glue
    by_type = defaultdict(lambda: [0, 0, 0])
    for t in tensors:
        b = by_type[(t["type_name"], len(t["dims"]) >= 2)]
        b[0] += 1
        b[1] += t["bytes"]
        b[2] += t["elements"]
    total = sum(t["bytes"] for t in tensors)
    print(f"\n== weight formats ({total / 2**30:.2f} GiB of tensor data) ==")
    print(f"  {'format':9} {'kind':7} {'count':>6} {'GiB':>8} {'bits/weight':>12}")
    for (tn, mat), (n, b, e) in sorted(by_type.items(), key=lambda x: -x[1][1]):
        print(f"  {tn:9} {'matrix' if mat else 'vector':7} {n:6d} {b / 2**30:8.3f} {b * 8 / max(e, 1):12.2f}")

    # per-layer layout: collapse the layer number
    shapes = defaultdict(Counter)
    for t in tensors:
        key = re.sub(r"^blk\.\d+\.", "blk.N.", t["name"])
        shapes[key][(t["type_name"], tuple(t["dims"]))] += 1
    print("\n== tensor layout (blk.N = any layer; dims are GGUF order, fastest first) ==")
    for key in sorted(shapes):
        for (tn, dims), n in shapes[key].most_common():
            print(f"  {key:44} {tn:8} {str(list(dims)):22} x{n}")

    # what one decoded token has to read: every matrix except the embedding table
    # (a gather), unless the output head is tied to it
    names = {t["name"] for t in tensors}
    tied = "output.weight" not in names
    per_token = sum(t["bytes"] for t in tensors if len(t["dims"]) >= 2 and (tied or t["name"] != "token_embd.weight"))
    print("\n== decode ceiling ==")
    print(f"  matrix bytes read per token: {per_token / 1e9:.2f} GB" + (" (output head tied to token_embd)" if tied else ""))
    print(f"  at {bandwidth:.0f} GB/s: at most {bandwidth * 1e9 / per_token:.0f} tok/s for one token per pass")
    print("  (a layer that is not run for every token, e.g. a draft head or an expert that is not routed to, lowers this)")
    fits = total / 2**30 < vram * 0.9
    print(f"  weights {total / 2**30:.2f} GiB vs {vram:.0f} GiB of VRAM: {'fits' if fits else 'DOES NOT FIT with room for a cache'}")

    gaps = []
    if arch not in ARCH_IMPLEMENTED:
        gaps.append(f"architecture '{arch}': no forward pass (bonsai-model implements {sorted(ARCH_IMPLEMENTED)}); write a new Forward")
    for (tn, mat), (n, b, e) in sorted(by_type.items(), key=lambda x: -x[1][1]):
        if not mat:
            if tn not in ("F32", "F16", "BF16"):
                gaps.append(f"{tn} vectors ({n}): dequantise on the host at load")
            continue
        share = b / total * 100
        if tn in DEVICE_MATRIX_TUNED:
            continue
        if tn in DEVICE_MATRIX_UNTUNED:
            gaps.append(f"{tn} matrices ({n}, {share:.0f}% of bytes): linear_dense runs them but was never tuned as a hot path")
        elif tn in DEVICE_DRAFT_ONLY:
            gaps.append(f"{tn} matrices ({n}, {share:.0f}% of bytes): only single-column q6_matvec* kernels exist; no batched (prefill) kernel")
        else:
            host = "host dequantiser exists" if tn in HOST_DEQUANT else "no host dequantiser either"
            gaps.append(f"{tn} matrices ({n}, {share:.0f}% of bytes): no device kernel ({host}); new Backend method + PTX")
    if meta.get("tokenizer.ggml.model") not in ("gpt2",):
        gaps.append(f"tokenizer model '{meta.get('tokenizer.ggml.model')}': bonsai-tok was only verified on a gpt2-style BPE vocabulary")
    print("\n== gaps against bonsai-rs today ==")
    for g in gaps or ["none found by this script (it does not check ops; compare the layer layout with bonsai-model)"]:
        print(f"  - {g}")

    if out:
        json.dump({
            "path": path, "arch": arch, "meta": {k: v for k, v in meta.items() if not isinstance(v, dict) and k != "tokenizer.chat_template"},
            "formats": [{"format": tn, "matrix": mat, "count": n, "bytes": b, "elements": e} for (tn, mat), (n, b, e) in by_type.items()],
            "layout": [{"name": k, "format": tn, "dims": list(d), "count": n} for k, c in shapes.items() for (tn, d), n in c.items()],
            "per_token_bytes": per_token, "ceiling_tok_s": bandwidth * 1e9 / per_token, "gaps": gaps,
        }, open(out, "w"), indent=1)
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
