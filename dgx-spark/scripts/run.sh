#!/usr/bin/env bash
# All-in-one run: setup -> download_and_verify -> serve -> guard watch -> smoke, then an optional bench.
#   QUANT=5.03bpw|2.86bpw  DRAFT=4.12bpw|3.17bpw|off  RUN_BENCH=1  bash scripts/run.sh
# Every stage is a script of its own and can run alone. The run stops at the first failing stage.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
mkdir -p "$RUN_DIR"

# One GPU owner at a time. The server is launched with fd 9 closed (serve.sh), so the lock is released when this script exits.
if command -v flock >/dev/null 2>&1; then
  exec 9>"$RECIPE_HOME/.gpu.lock"
  flock -n 9 || { echo "RUN FAIL: another run holds $RECIPE_HOME/.gpu.lock" >&2; exit 1; }
else
  echo "NOTE: flock not found; no GPU lock taken" >&2
fi

stage() { echo; echo "== $* =="; }
stage "1/5 setup";             bash "$HERE/setup.sh"
stage "2/5 download + verify"; bash "$HERE/download_and_verify.sh"
stage "3/5 serve";             bash "$HERE/serve.sh"
stage "4/5 guard watch";       bash "$HERE/guard.sh" watch
stage "5/5 smoke";             bash "$HERE/smoke.sh"

if [[ "${RUN_BENCH:-0}" == 1 ]]; then
  bench_args=(--model "$PACK_NAME" --json "$RUN_DIR/bench-$QUANT-$DRAFT.json")
  if [[ -n "${BENCH_PROMPT_TOKENS:-}" ]]; then bench_args+=(--prompt-tokens "$BENCH_PROMPT_TOKENS"); fi
  stage "bench: single stream"; python3 "$HERE/bench.py" "${bench_args[@]}"
  if (( MAX_BATCH_SIZE >= 4 )); then
    stage "bench: 4 concurrent streams"; python3 "$HERE/bench_concurrency.py" --model "$PACK_NAME" --n 4 --tag "$QUANT-$DRAFT"
  else
    echo; echo "NOTE: concurrency bench skipped: it needs MAX_BATCH_SIZE >= 4 (currently $MAX_BATCH_SIZE)."
  fi
fi
echo; echo "RUN COMPLETE: QUANT=$QUANT DRAFT=$DRAFT"
