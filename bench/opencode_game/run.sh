#!/bin/bash
# usage: GAME_DIR=<empty dir> [OPENCODE=<path>] run.sh [PROMPT.md]
# Runs one opencode session on the prompt in GAME_DIR and records start.ts / end.ts / run.log.
# Start tslog.py on the server log first, writing to $GAME_DIR/server-ts.log.
set -u
: "${GAME_DIR:?set GAME_DIR to the directory the game is written in}"
OPENCODE=${OPENCODE:-opencode}
PROMPT=${1:-$(dirname "$(readlink -f "$0")")/PROMPT.md}
mkdir -p "$GAME_DIR" && cd "$GAME_DIR" || exit 1
[ -f package.json ] || echo '{"type":"module"}' > package.json
rm -f end.ts
date +%s.%N > start.ts
"$OPENCODE" run --auto --thinking --title opencode-game-bench "$(cat "$PROMPT")" 2>&1 | tee run.log
date +%s.%N > end.ts
