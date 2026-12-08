# Reference servers: how to run them fairly

The reference has two jobs: a speed target, and a correctness oracle. Only a server running the same weights can be the oracle.

## llama.cpp (`llama-server`)

Runs the GGUF itself, so it is both target and oracle. Use a build with CUDA; check which checkout or binary the machine has before building one. A model in a fork-only format needs that fork's binary.

```bash
llama-server -m MODEL.gguf -ngl 99 -fa on -c <ctx> -np 1 --jinja --host 127.0.0.1 --port 8897
```

- `-ngl 99`: every layer on the GPU. If it does not fit, it is not a comparison of GPU engines.
- `-np 1`: one sequence, as decodrs-server runs.
- Match the cache settings to what decodrs does for this model (`-ctk` / `-ctv` quantise the key/value cache), and say in the report what each side used.
- Use the same context size on both sides.
- Speculative drafting: measure with it off first. If the model has a draft head and decodrs uses it, measure the reference both ways and label the rows.
- For fixtures, `-ngl 0` gives CPU arithmetic, which is the cleaner oracle for log-probabilities; the GPU build is the speed target.

It has `/tokenize`, `/detokenize`, `/apply-template` and `/completion` with `n_probs`, which is what the fixture tools use.

## vLLM

Usually a speed target only. vLLM's GGUF loading is limited and it is normally run from the original Hugging Face weights, at 16-bit or with its own quantisation. That is a different model numerically: do not expect identical output, and say so in the report. Check vLLM's current documentation for GGUF support and flags before relying on any of this; it changes between releases.

```bash
vllm serve <hf-model-or-path> --port 8898 --max-model-len <ctx> --gpu-memory-utilization 0.9
```

- It may not fit: 16-bit weights of a model whose GGUF fits in 10 GB usually do not. Then vLLM is not a usable reference on this card; say so and use llama.cpp.
- vLLM is built for many requests at once. A single-stream number understates what it is for; the comparison here is single-stream because that is what decodrs-server does. State that.
- It caches prompt prefixes by default. The benchmark script tags every prompt to defeat that inside one invocation; restart vLLM, or pass a new `--salt`, between invocations.
- This path of `bench_openai.py` (no `/tokenize`, prompt cut by a calibrated characters-per-token ratio) has not been exercised against a real vLLM server. Check the reported prompt token counts are close to the requested sizes the first time.

## Installing a reference

Only after the user has said yes (phase 0). Check first that the machine does not already have a build somewhere off `PATH`. Never `sudo`; never system-wide.

llama.cpp, CUDA build (needs `git`, `cmake`, a C++ compiler and the CUDA toolkit; about 1 GB and 5-15 minutes):

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp <dir>/llama.cpp
cmake -S <dir>/llama.cpp -B <dir>/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build <dir>/llama.cpp/build --target llama-server -j
```

A model in a fork-only format needs that fork instead: find it from the model card. The login shell may export `LLAMA_ARG_*` variables that change how the server runs; unset them for a benchmark.

vLLM, in its own virtual environment (about 10 GB with PyTorch):

```bash
uv venv <dir>/vllm-venv && uv pip install --python <dir>/vllm-venv/bin/python vllm
```

(`python3 -m venv` and `pip` do the same without `uv`.) It also downloads the original weights from Hugging Face on first start, often several times the GGUF's size: include that in what you ask the user.

Afterwards run `env_check.py --llama-server <path>` (or `--vllm <path>`) to confirm, and record in the report which commit or version was benchmarked.

## Fairness checklist

- Same machine, same card, nothing else on the GPU (`nvidia-smi`), one server at a time.
- Same text file, same sizes, same number of generated tokens, temperature 0.
- Warm up before timing: the card idles at a low clock, and a first request after start is slower. The script sends one warm-up request.
- Compare prompt token counts first. If they differ between servers running the same model, the tokenizer or template differs and the speed numbers are not comparable.
- Report the median and the spread, not the best run.
- Client-side prefill speed includes computing the first token; on short prompts that is a visible share. Where both servers report their own timings, quote those too.
