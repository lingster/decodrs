#!/usr/bin/env python3
"""Write a varied differential-test corpus: <outdir>/NNNNN.txt files.
usage: qwen_corpus.py OUTDIR [N] [REPO_ROOT...]
Mix: slices of source files, random unicode (every category), mixed whitespace,
contractions and case runs, digits, special-token spellings."""
import os, random, subprocess, sys, unicodedata

out = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
roots = sys.argv[3:] or ["."]
rng = random.Random(int(os.environ.get("SEED", "1234")))
os.makedirs(out, exist_ok=True)

files = []
for r in roots:
    for d, _, fs in os.walk(r):
        if "/.git" in d or "/target" in d or "/node_modules" in d:
            continue
        for f in fs:
            if f.endswith((".rs", ".py", ".md", ".toml", ".json", ".jinja", ".sh", ".yml", ".txt", ".ptx", ".cu")):
                p = os.path.join(d, f)
                try:
                    if 0 < os.path.getsize(p) < 2_000_000:
                        files.append(p)
                except OSError:
                    pass
texts = []
for p in files:
    try:
        texts.append(open(p, encoding="utf-8").read())
    except Exception:
        pass

cats = {}
for cp in range(0x20, 0x30000):
    if 0xD800 <= cp < 0xE000:
        continue
    cats.setdefault(unicodedata.category(chr(cp)), []).append(cp)
allcats = list(cats)
WS = [" ", "  ", "   ", "\t", "\n", "\r\n", "\r", "\n\n", " \n", " ", " ", "　", " ", "\x0b", "\x0c", "\u0085"]
WORDS = ["Hello", "world", "don't", "I'M", "WE'LL", "it's", "HTTPServer", "camelCase", "snake_case", "ÀÉÎ", "straße", "ǅungla", "x", "A", "ab", "ABc", "naïve", "résumé", "Ünï", "İstanbul", "ǈ", "ʰ", "é", "क्ष", "日本語", "中文", "한국어", "Привет", "مرحبا", "😀", "0", "12", "12345", "3.14", "١٢٣", "²", "½", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "<|vision_start|>", "<|image_pad|>", "<|video_pad|>", "<|fim_pad|>", "<|file_sep|>", "<|repo_name|>", "<|nonexistent|>", "<|im_end", "<|"]
if os.environ.get("SPECIALS"):  # one special-token spelling per line (dumped from the vocab)
    WORDS += [l for l in open(os.environ["SPECIALS"], encoding="utf-8").read().split("\n") if l]
PUNCT = list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~") + ["...", "->", "=>", "::", "//", "/*", "*/", "—", "“", "”", "¿"]

def rand_unicode(k):
    return "".join(chr(rng.choice(cats[rng.choice(allcats)])) for _ in range(k))

def mixed(k):
    parts = []
    for _ in range(k):
        t = rng.random()
        if t < 0.35: parts.append(rng.choice(WORDS))
        elif t < 0.6: parts.append(rng.choice(WS) * rng.randint(1, 4))
        elif t < 0.8: parts.append(rng.choice(PUNCT))
        elif t < 0.9: parts.append(str(rng.randint(0, 10**rng.randint(1, 8))))
        else: parts.append(rand_unicode(rng.randint(1, 4)))
    return "".join(parts)

def slice_text():
    t = rng.choice(texts)
    a = rng.randrange(len(t)) if t else 0
    return t[a:a + rng.choice([20, 100, 400, 1500, 6000])]

gens = [slice_text, lambda: rand_unicode(rng.randint(1, 60)), lambda: mixed(rng.randint(1, 40)),
        lambda: mixed(rng.randint(40, 300)), lambda: "".join(rng.choice(WS) for _ in range(rng.randint(1, 30))),
        lambda: "".join(rng.choice("aAbB'sStT \n") for _ in range(rng.randint(1, 40)))]
weights = [0.35, 0.15, 0.2, 0.1, 0.1, 0.1]
for i in range(n):
    s = rng.choices(gens, weights)[0]()
    if not s:
        s = " "
    open(os.path.join(out, f"{i:05d}.txt"), "w", encoding="utf-8", newline="").write(s)
print("wrote", n, "cases from", len(texts), "source files")
