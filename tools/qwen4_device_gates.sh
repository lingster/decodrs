#!/usr/bin/env bash
# The qwen4exp device session in one command: build, timing, tiny-model and
# real-file gates on the two-card backend, serving smoke and benchmarks, and
# the two earlier models' GPU suites. Needs both cards to itself.
#
#   tools/qwen4_device_gates.sh [stage ...]     stages: build tiny bench real coder a3b serve regress (default: all)
#
# Logs go to $LOGS (default /data/cache/bonsai/q-dev-logs/<date-time>/), one file per stage.
set -u
cd "$(dirname "$0")/.."
export CARGO_HOME=/data/cache/bonsai/cargo RUSTUP_HOME=/data/cache/bonsai/rustup
export PATH=/data/cache/bonsai/cargo/bin:/opt/cuda/bin:$PATH
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/data/cache/bonsai/target-qwen-dev}
# a device test that cannot open its GPU context fails instead of skipping (two cards: 2)
export DECODRS_REQUIRE_GPU=${DECODRS_REQUIRE_GPU:-2}
GEN=/data/cache/bonsai/qwen38-gguf/general/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
CODER=/data/cache/bonsai/qwen38-gguf/coder/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf
A3B=/data/cache/bonsai/qwen4-35b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
REF=/data/cache/bonsai/qwen38-ref
LOGS=${LOGS:-/data/cache/bonsai/q-dev-logs/$(date +%Y%m%d-%H%M)}
PORT=${PORT:-8093}
mkdir -p "$LOGS"
stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(build tiny bench real coder a3b serve regress)
status=0

step() { # name, command...: run, log, record pass/fail
    local name=$1; shift
    echo "== $name -> $LOGS/$name.log"
    local t0=$SECONDS
    if "$@" >"$LOGS/$name.log" 2>&1; then r=ok; else r=FAILED; status=1; fi
    echo "   $r in $((SECONDS - t0)) s"
    echo "$name: $r ($((SECONDS - t0)) s)" >>"$LOGS/summary.txt"
}

T=(cargo test --release -p decodrs-model --test)

serve() {
    local bin=$CARGO_TARGET_DIR/release/decodrs-server
    "$bin" -m "$GEN" -np 4 -c 65536 --reasoning-effort default --port "$PORT" >"$LOGS/server.log" 2>&1 &
    local pid=$!
    for _ in $(seq 600); do curl -sf "localhost:$PORT/health" >/dev/null && break; sleep 1; done
    local u="http://localhost:$PORT"
    curl -s "$u/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":200,"temperature":0}' >"$LOGS/chat.json"
    curl -s "$u/v1/chat/completions" -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}],"max_tokens":400,"temperature":0,
        "tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}' >"$LOGS/tool.json"
    python3 bench/agentbench.py run "$u" --trace "$REF/agentbench/trace.json" --label decodrs --out "$LOGS/agentbench1.json" >"$LOGS/agentbench1.txt" 2>&1
    python3 bench/agentbench.py run "$u" --trace "$REF/agentbench/trace.json" --label decodrs-2nd --salt second --out "$LOGS/agentbench2.json" >"$LOGS/agentbench2.txt" 2>&1
    kill "$pid"; wait "$pid"; sleep 5
    # single stream, as the reference was measured (-np 1)
    "$bin" -m "$GEN" -np 1 -c 32768 --reasoning-effort default --port "$PORT" >"$LOGS/server-np1.log" 2>&1 &
    pid=$!
    for _ in $(seq 600); do curl -sf "localhost:$PORT/health" >/dev/null && break; sleep 1; done
    local sizes
    sizes=$(python3 -c "import json;print(','.join(str(r['size']) for r in json.load(open('$REF/ref.json'))['rows']))")
    python3 .claude/skills/gguf-port/scripts/bench_openai.py run "$u" --label decodrs --out "$LOGS/bench.json" --text bench/prompt.md --sizes "$sizes" --gen 200 --runs 3
    python3 .claude/skills/gguf-port/scripts/bench_openai.py compare "$REF/ref.json" "$LOGS/bench.json"
    kill "$pid"; wait "$pid"
    grep -q '"tool_calls"' "$LOGS/tool.json" && grep -q 'Paris' "$LOGS/chat.json" && [ -s "$LOGS/bench.json" ] && [ -s "$LOGS/agentbench2.json" ]
}

for s in "${stages[@]}"; do
    case $s in
    build) step build cargo build --release --workspace --examples --tests ;;
    tiny)
        step tiny-nv env DECODRS_Q4_BACKEND=nv "${T[@]}" qwen4_batch -- --test-threads=1 --nocapture
        step tiny-nv2 env DECODRS_Q4_BACKEND=nv2 "${T[@]}" qwen4_batch -- --test-threads=1 --nocapture ;;
    bench)
        step bench-512 cargo run --release -p decodrs-model --example q4_bench -- "$GEN" 512 1,8
        step bench-4096 cargo run --release -p decodrs-model --example q4_bench -- "$GEN" 4096 1,8 ;;
    real)
        step real-next env DECODRS_Q4_BUDGET_MIB=2000 DECODRS_Q4_BACKEND=nv2 DECODRS_QWEN4_MODEL="$GEN" "${T[@]}" qwen4_batch_real -- --test-threads=1 --nocapture next_
        step real-greedy env DECODRS_Q4_BUDGET_MIB=2000 DECODRS_Q4_BACKEND=nv2 DECODRS_QWEN4_MODEL="$GEN" "${T[@]}" qwen4_batch_real -- --test-threads=1 --nocapture greedy_general ;;
    coder) step real-coder env DECODRS_Q4_BUDGET_MIB=2000 DECODRS_Q4_BACKEND=nv2 DECODRS_QWEN4_CODER_MODEL="$CODER" "${T[@]}" qwen4_batch_real -- --test-threads=1 --nocapture coder ;;
    a3b)
        # Qwen4-35B-A3B: one replica on one card
        step a3b-next env DECODRS_REQUIRE_GPU=1 DECODRS_Q4_BUDGET_MIB=2000 DECODRS_Q4_BACKEND=nv DECODRS_QWEN4_35B_MODEL="$A3B" "${T[@]}" qwen4_batch_real -- --test-threads=1 --nocapture a3b_next_
        step a3b-greedy env DECODRS_REQUIRE_GPU=1 DECODRS_Q4_BUDGET_MIB=2000 DECODRS_Q4_BACKEND=nv DECODRS_QWEN4_35B_MODEL="$A3B" "${T[@]}" qwen4_batch_real -- --test-threads=1 --nocapture greedy_a3b ;;
    serve) step serve serve ;;
    regress)
        step workspace cargo test --release --workspace --no-fail-fast
        step bonsai-gpu env DECODRS_MODEL=/home/ling/workarea/vllm-qwen3.8/Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf cargo test --release -p decodrs-model -- --test-threads=1
        step inkling-gpu env DECODRS_INKLING_MODEL=/data/cache/bonsai/inkling-gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf DECODRS_INK_BACKEND=nv cargo test --release -p decodrs-model -- --test-threads=1 ;;
    *) echo "unknown stage $s"; exit 2 ;;
    esac
done
echo "summary: $LOGS/summary.txt"
exit $status
