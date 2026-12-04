#!/usr/bin/env bash
# Start TabbyAPI on the ExLlamaV3 fork, detached, serving $PACK_NAME at http://$HOST:$PORT/v1.
# With DRAFT=4.12bpw or 3.17bpw the DSpark drafter subfolder is attached with draft_mode: model.
# DRAFT=off writes no draft block.
#   bash scripts/serve.sh              start (returns once the process is launched)
#   DRY_RUN=1 bash scripts/serve.sh    print the config and the environment, start nothing
#   FOREGROUND=1 bash scripts/serve.sh run attached
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"

die() { echo "SERVE FAIL: $*" >&2; exit 1; }

(( CACHE_SIZE % 256 == 0 )) || die "CACHE_SIZE must be a multiple of 256 (got $CACHE_SIZE)"
(( CACHE_SIZE >= MAX_SEQ_LEN )) || die "CACHE_SIZE ($CACHE_SIZE) must be >= MAX_SEQ_LEN ($MAX_SEQ_LEN)"
case "$CACHE_MODE" in
  FP16) ;;
  Q8|Q6|Q4) echo "NOTE: CACHE_MODE=$CACHE_MODE is untested for this model; FP16 is the setting under test." ;;
  *) die "bad CACHE_MODE=$CACHE_MODE" ;;
esac
(( MAX_BATCH_SIZE == 1 )) || echo "NOTE: MAX_BATCH_SIZE=$MAX_BATCH_SIZE: the drafter stands down while more than one stream is active (see README)."
case "$DRAFT" in 4.12bpw|3.17bpw|off) ;; *) die "bad DRAFT=$DRAFT (4.12bpw, 3.17bpw or off)" ;; esac
# The C++ side reads EXL3_GRAPHS once, at process start. The Python graph gate needs it set to 0 before launch.
if [[ "${MINICPM5_GRAPH:-0}" == 1 && "${EXL3_GRAPHS:-}" != 0 ]]; then
  die "MINICPM5_GRAPH=1 also needs EXL3_GRAPHS=0 exported (read once at process start). Run: MINICPM5_GRAPH=1 EXL3_GRAPHS=0 bash scripts/serve.sh"
fi
# Auth stays on for any address other than the two loopback addresses. Use 127.0.0.2 when 127.0.0.1:PORT is
# held by a relay (WSL port forwarding answers on 127.0.0.1 for services on the Windows side).
case "$HOST" in 127.0.0.1|127.0.0.2) DISABLE_AUTH=true ;; *) DISABLE_AUTH=false ;; esac

CONFIG=$(cat <<YAML
network:
  host: $HOST
  port: $PORT
  disable_auth: $DISABLE_AUTH
logging:
  log_generation_params: false
  log_requests: false
model:
  model_dir: $RUN_DIR/models
  model_name: $PACK_NAME
  backend: exllamav3
  max_seq_len: $MAX_SEQ_LEN
  cache_size: $CACHE_SIZE
  cache_mode: $CACHE_MODE
  chunk_size: $CHUNK_SIZE
  max_batch_size: $MAX_BATCH_SIZE
# Fallback for clients that send no sampler values. Client values still win.
sampling:
  temperature: {override: $TEMPERATURE, force: false}
YAML
)
# MiniCPM5 packs have no MTP head. The DSpark drafter is a separate model: draft_mode is model, not mtp.
if [[ "$DRAFT" != off ]]; then
  CONFIG+=$'\n'"draft_model:"$'\n'"  draft_mode: model"$'\n'"  draft_model_dir: $RUN_DIR/draft"$'\n'"  draft_model_name: $DRAFT_MODEL_NAME"
fi

knob_line=""
for k in "${MINICPM5_KNOBS[@]}"; do
  if [[ -n "${!k+x}" ]]; then export "$k=${!k}"; knob_line+=" $k=${!k}"; else knob_line+=" $k=(fork default)"; fi
done

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo "# config.yml -> $RUN_DIR/config.yml"
  echo "$CONFIG"
  echo "# env: CUDA_HOME=${CUDA_HOME:-<unset>} TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR ulimit -n 65536"
  echo "# knobs:$knob_line"
  echo "# pack: $MODEL_DIR"
  echo "# drafter: ${DRAFT_DIR:-none}"
  echo "# cmd: (cd $RECIPE_HOME/tabbyAPI && $PY main.py --config $RUN_DIR/config.yml)"
  exit 0
fi

[[ -x "$PY" ]] || die "run scripts/setup.sh first"
[[ -f "$MODEL_DIR/config.json" ]] || die "pack not found at $MODEL_DIR; run scripts/download_and_verify.sh"
if [[ "$DRAFT" != off && ! -f "$DRAFT_DIR/model.safetensors" ]]; then
  die "DSpark drafter not found at $DRAFT_DIR; run: bash scripts/download_and_verify.sh --drafter"
fi
if [[ -f "$RECIPE_HOME/.exl3_ref" && "$(cat "$RECIPE_HOME/.exl3_ref")" != "$EXL3_REF" ]]; then
  die "runtime was built at $(cat "$RECIPE_HOME/.exl3_ref"), env.sh pins $EXL3_REF; re-run scripts/setup.sh"
fi
if [[ -f "$RUN_DIR/server.pid" ]] && kill -0 "$(cat "$RUN_DIR/server.pid")" 2>/dev/null; then
  die "already running (pid $(cat "$RUN_DIR/server.pid")). Stop it first: bash scripts/guard.sh stop"
fi
if (exec 3<>"/dev/tcp/$HOST/$PORT") 2>/dev/null; then
  die "port $PORT on $HOST is in use by another process. Pick another: PORT=8001 bash scripts/serve.sh"
fi
verify_runtime

# One symlink per directory, so /v1/models lists exactly this pack. Stale links from an earlier run are replaced.
mkdir -p "$RUN_DIR/models" "$RUN_DIR/draft"
rm -f "$RUN_DIR/models/"* "$RUN_DIR/draft/"* 2>/dev/null || true
ln -sfn "$MODEL_DIR" "$RUN_DIR/models/$PACK_NAME"
if [[ "$DRAFT" != off ]]; then ln -sfn "$DRAFT_DIR" "$RUN_DIR/draft/$DRAFT_MODEL_NAME"; fi
echo "$CONFIG" > "$RUN_DIR/config.yml"

# WSL2 and many desktops default to 1024 open files; the CUDA driver then fails mid-load.
ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

echo "serving $PACK_NAME on http://$HOST:$PORT/v1  ctx=$MAX_SEQ_LEN cache=$CACHE_SIZE $CACHE_MODE batch=$MAX_BATCH_SIZE draft=$DRAFT temperature-fallback=$TEMPERATURE"
echo "knobs:$knob_line"
cd "$RECIPE_HOME/tabbyAPI"
if [[ "${FOREGROUND:-0}" == 1 ]]; then exec "$PY" main.py --config "$RUN_DIR/config.yml"; fi
# 9>&- : the server must not inherit the GPU lock descriptor that run.sh holds.
setsid nohup "$PY" main.py --config "$RUN_DIR/config.yml" > "$RUN_DIR/server.log" 2>&1 < /dev/null 9>&- &
echo $! > "$RUN_DIR/server.pid"
echo "LAUNCHED pid $(cat "$RUN_DIR/server.pid"), log $RUN_DIR/server.log"
echo "Wait for it: bash scripts/guard.sh watch"
