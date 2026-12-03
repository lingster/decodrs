#!/usr/bin/env bash
# Differential test of the tokenizer against llama.cpp on Qwen3.8-Flash-Next.
# usage: qwen_diff.sh <first-shard.gguf> <llama.cpp build dir with libllama> <work dir> [N=12000] [SEED=1234]
# Builds ref_tokenize.cpp (vocab_only: no tensor data is read) and the tokcheck example,
# writes N cases (x2 for parse_special off/on) and diffs the id lists. Prints the mismatch count.
set -euo pipefail
GGUF=$1; LLAMA=$2; WORK=$3; N=${4:-12000}; export SEED=${5:-1234}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK"
python3 - "$GGUF" "$WORK/specials.txt" <<'PY'
import os, sys
for p in (os.environ.get('GGUF_PY', ''),):
    if p: sys.path.insert(0, p)
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
f = r.fields['tokenizer.ggml.tokens']; t = r.fields['tokenizer.ggml.token_type']
open(sys.argv[2], 'w').write('\n'.join(bytes(f.parts[i]).decode('utf8', 'replace') for i, ty in zip(f.data, (int(t.parts[j][0]) for j in t.data)) if ty in (3, 4)))
PY
g++ -O2 -I"$LLAMA/include" -I"$LLAMA/ggml/include" "$HERE/ref_tokenize.cpp" -o "$WORK/reftok" \
  -L"$LLAMA/build/bin" -lllama -Wl,-rpath,"$LLAMA/build/bin"
SPECIALS="$WORK/specials.txt" python3 "$HERE/qwen_corpus.py" "$WORK/corpus" "$N" "$HERE/../../.."
cargo run -q --release -p decodrs-tok --example tokcheck -- "$GGUF" "$WORK/corpus" | cut -f1,2,4 > "$WORK/ours.txt"
"$WORK/reftok" "$GGUF" "$WORK/corpus" | cut -f1,2,4 > "$WORK/ref.txt"
echo "requests: $(wc -l < "$WORK/ours.txt")  mismatches: $(diff "$WORK/ours.txt" "$WORK/ref.txt" | grep -c '^<' || true)"
