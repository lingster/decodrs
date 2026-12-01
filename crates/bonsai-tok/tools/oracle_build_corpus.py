import os, random, glob, sys
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for f in glob.glob(out + '/*.txt'): os.remove(f)
samples = []
def add(name, text):
    samples.append((name, text))

hand = [
 "Hello world", "Hello, world!", " leading space", "trailing space ", "  two leading", "tabs\tand\t\ttabs",
 "\n", "\n\n\n", "\r\n", "a\r\nb\rc\n", "   \n   \n", "x  \n  y", "\t\n\t", " ", "  ", "   ", "\u3000\u3000x",
 "I'm, you're, he's, they've, we'll, I'd, don't", "I'M YOU'RE HE'S THEY'VE WE'LL I'D DON'T", "'s 'S 'Ll 'lL",
 "\u0130'S ' s", "'\u212a", "rock'n'roll", "''''", "it's'", "3.14159 1,000,000 1e10 0x1F 12345678901234567890",
 "١٢٣ ٤٥٦ ⅫⅣ ½ ²³", "price: $100.00 (€90, ¥1000)", "a+b=c; x<=y && z!=w || !q",
 "def f(x):\n    return x**2  # square\n\n\nclass A:\n\tpass\n",
 "fn main() {\n    let v: Vec<u32> = vec![1, 2, 3];\n    println!(\"{:?}\", v);\n}\n",
 '{"key": "value", "n": [1, 2.5, -3e4], "nested": {"a": null, "b": true}}',
 "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello!<|im_end|>\n",
 "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
 "<tool_response>\n{\"temp\": 21}\n</tool_response>", "<think>reasoning</think>answer", "<|endoftext|><|endoftext|>",
 "<|im_start|><|im_end|>", "<|im_start|", "<|im_start|>>", "<<|im_start|>>", "x<|im_end|>y", " <|im_end|> ",
 "<|fim_prefix|>def<|fim_suffix|>pass<|fim_middle|>", "<|vision_start|><|image_pad|><|vision_end|>", "[PAD248077]",
 "<think><think></think>", "</think>", "<tool_call><tool_call>", "<|repo_name|>r<|file_sep|>f", "<tts_pad><|audio_pad|>",
 "中文测试，你好世界！这是一个句子。", "日本語のテキスト、カタカナとひらがな。", "한국어 텍스트입니다.", "Привет, мир! Как дела?",
 "Γειά σου Κόσμε", "مرحبا بالعالم", "שלום עולם", "नमस्ते दुनिया", "สวัสดีชาวโลก", "Xin chào thế giới",
 "e\u0301 a\u0300 n\u0303 \u0301alone \u0301\u0301 x\u20dd", "Z\u0351\u036b\u0343\u036a\u0302\u036b\u033d\u034f\u0334\u0319\u0324\u031e\u0349\u035a\u032f\u031e\u0320\u034dA\u036b\u0357\u0334\u0362\u0335\u031c\u0330\u0354L\u0368\u0367\u0369\u0358\u0320G\u0311\u0357\u030e\u0305\u035b\u0341\u0334\u033b\u0348\u034d\u0354\u0339O\u0342\u030c\u030c\u0358\u0328\u0335\u0339\u033b\u031d\u0333",
 "😀😃😄 👍🏽 👨‍👩‍👧‍👦 🇫🇷 ❤️ ✨", "emoji😀in😀words", "\u200b\u200c\u200d\ufeff zero width", "\u00a0nbsp\u00a0", "a\u2028b\u2029c\u0085d",
 "\x00\x01\x02\x7f control chars", "\ufffd replacement", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 𝟙𝟚𝟛", "ﬁ ﬂ ﬃ", "Ａ全角ＡＢＣ１２３",
 "....!!!???---___===", "...\n\n", "!!!\r\n\r\n", " !!!\n", "x !\ny", "=====\n\n\n====", "http://example.com/path?q=1&r=2#frag",
 "user@example.com", "C:\\Windows\\System32", "/usr/local/bin", "snake_case camelCase PascalCase kebab-case SCREAMING_CASE",
 "    indented\n        more\n\t\tmixed  \t ", "a" * 1000, " " * 500, "\n" * 300, "ab " * 300, "😀" * 100, "中" * 500,
]
for i, h in enumerate(hand):
    add('hand_%03d' % i, h)

# real files
files = []
for pat in ['/home/ling/workarea/llama.cpp/docs/**/*.md', '/home/ling/workarea/llama.cpp/README.md',
            '/home/ling/workarea/llama.cpp/src/llama-vocab.cpp', '/home/ling/workarea/llama.cpp/src/llama-sampler.cpp',
            '/home/ling/workarea/llama.cpp/convert_hf_to_gguf.py', '/home/ling/workarea/llama.cpp/gguf-py/gguf/*.py',
            '/home/ling/workarea/llama.cpp/tools/server/README.md', '/home/ling/workarea/llama.cpp/models/templates/*.jinja',
            '/home/ling/workarea/llama.cpp/**/*.json', '/home/ling/workarea/bonsai-rs/**/*.rs',
            '/home/ling/workarea/llama.cpp/tests/test-tokenizer-*.cpp', '/home/ling/workarea/llama.cpp/scripts/*.py',
            '/home/ling/workarea/llama.cpp/scripts/*.sh']:
    files += glob.glob(pat, recursive=True)
seen = set(); n = 0
for f in files:
    if f in seen or not os.path.isfile(f): continue
    seen.add(f)
    try: t = open(f, encoding='utf-8').read()
    except Exception: continue
    if not t: continue
    CH = 48000
    for k in range(0, min(len(t), 400000), CH):
        add('file_%04d_%d' % (n, k // CH), t[k:k+CH])
    n += 1

# fuzz
random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
pools = [
  "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789", " \t\n\r", " ", "'\"`", "!@#$%^&*()-_=+[]{};:,.<>/?\\|~",
  "中文日本語한국어", "éèêëàâäôöûüçñ", "\u0301\u0300\u0308\u0327\u20dd\u0489\u093f\u0e31", "😀👍🏽❤️✨🇫🇷‍", "\u00a0\u3000\u2028\u2009\u200b\u0085\u1680",
  "١٢٣٤ⅫⅣ½²", "абвгдАБВГД", "αβγΔΩ", "مرحباשלוםनमस्ते", "\x00\x01\x1f\x7f", "ſßİıǅ\u212a",
]
specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|endoftext|>", "<|fim_pad|>", "<tool_response>"]
for i in range(1500):
    L = random.choice([5, 20, 60, 200, 1000])
    s = []
    for _ in range(L):
        r = random.random()
        if r < 0.02: s.append(random.choice(specials))
        elif r < 0.04: s.append("'" + random.choice("sStTmMdDrReEvVlL") + random.choice("eElL "))
        else:
            pool = random.choice(pools)
            s.append(random.choice(pool) * random.choice([1, 1, 1, 2, 3, 7]))
    add('fuzz_%04d' % i, ''.join(s))

tot = 0
for name, text in samples:
    with open(os.path.join(out, name + '.txt'), 'w', encoding='utf-8', newline='') as fh:
        fh.write(text)
    tot += len(text.encode())
print(len(samples), 'samples', tot, 'bytes', n, 'files')
