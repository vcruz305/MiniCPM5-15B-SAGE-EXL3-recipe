#!/usr/bin/env bash
# Pins, paths and settings for the MiniCPM5-15B-A2.5B EXL3 recipe, DGX Spark folder.
# Sourced by every script. Installs nothing. Override any value by exporting it before a script runs.
#
#   QUANT=5.03bpw|2.86bpw              target pack (default 5.03bpw)
#   DRAFT=auto|4.12bpw|3.17bpw|off    DSpark drafter subfolder, or no drafting
#                                     (auto: 4.12bpw with 5.03bpw, 3.17bpw with 2.86bpw)
#
# Pack and drafter revisions are immutable pins. The SHA256SUMS files decide what the files must be.

# --- runtime pins -----------------------------------------------------------------------------
# ExLlamaV3 fork: the commit that registers MiniCPM5MoEForCausalLM and the DSpark drafter path.
export EXL3_REPO="${EXL3_REPO:-https://github.com/vcruz305/exllamav3.git}"
export EXL3_REF="${EXL3_REF:-105936553aaa3d108fe144a3d4eea1e3286bb775}"
# TabbyAPI fork, pinned commit (the install pin for this recipe).
export TABBY_REPO="${TABBY_REPO:-https://github.com/vcruz305/tabbyAPI.git}"
export TABBY_REF="${TABBY_REF:-a2898191eed710b55066d699ce829a976b4b3272}"
# PyTorch row for this folder: aarch64 host, CUDA 13.0 toolkit, sm_121 (GB10).
export TORCH_SPEC="${TORCH_SPEC:-torch==2.13.0}"
export TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
export CUDA_TAG="13.0"

# --- packs ------------------------------------------------------------------------------------
export QUANT="${QUANT:-5.03bpw}"
export DRAFT="${DRAFT:-auto}"

# select_quant <5.03bpw|2.86bpw>: sets the target pack's repo, pinned revision, local name and checksum file.
select_quant() {
  case "$1" in
    5.03bpw) PACK_REPO=vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-5.03bpw
             PACK_REV=433e548162e7f529950a42e30833eec90fec205f ;;
    2.86bpw) PACK_REPO=vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-2.86bpw
             PACK_REV=22ae02fe2ebcfc1bef5269c0e53ba1c93dad2449 ;;
    *) echo "bad QUANT=$1 (5.03bpw or 2.86bpw)" >&2; return 1 ;;
  esac
  PACK_NAME="MiniCPM5-15B-A2.5B-SAGE-REXL3-$1"
  SUMS_PACK="SHA256SUMS.$1"
  export PACK_REPO PACK_REV PACK_NAME SUMS_PACK
}
select_quant "$QUANT" || { echo "bad QUANT=$QUANT" >&2; exit 1; }

# The drafter is one repo with one subfolder per bit width. Only the subfolder named by DRAFT is served.
export DRAFT_REPO="${DRAFT_REPO:-vcruz305/MiniCPM5-15B-A2.5B-DSpark-SAGE-REXL3}"
export DRAFT_REV="${DRAFT_REV:-746b739625c93b9cbd0d5e00ea42eb5e12b0655f}"
export DRAFT_NAME="${DRAFT_NAME:-MiniCPM5-15B-A2.5B-DSpark-SAGE-REXL3}"
export SUMS_DRAFT="SHA256SUMS.dspark"
if [[ "$DRAFT" == auto ]]; then
  case "$QUANT" in 5.03bpw) DRAFT=4.12bpw ;; 2.86bpw) DRAFT=3.17bpw ;; esac
fi
case "$DRAFT" in
  4.12bpw|3.17bpw) export DRAFT_MODEL_NAME="$DRAFT_NAME-$DRAFT" ;;
  off)             export DRAFT_MODEL_NAME="" ;;
  *) echo "bad DRAFT=$DRAFT (auto, 4.12bpw, 3.17bpw or off)" >&2; exit 1 ;;
esac
export DRAFT

# --- paths ------------------------------------------------------------------------------------
_RECIPE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECIPE_ROOT="${RECIPE_ROOT:-$_RECIPE_ROOT}"
export RECIPE_HOME="${RECIPE_HOME:-$HOME/minicpm5-exl3}"     # venv, fork, TabbyAPI, run directory
export MODELS_DIR="${MODELS_DIR:-$HOME/models}"              # each pack is a directory directly under this
export MODEL_DIR="${MODEL_DIR:-$MODELS_DIR/$PACK_NAME}"      # the selected target pack
export DRAFT_ROOT="$MODELS_DIR/$DRAFT_NAME"                  # the whole drafter repo (both subfolders)
if [[ "$DRAFT" == off ]]; then export DRAFT_DIR=""; else export DRAFT_DIR="$DRAFT_ROOT/$DRAFT"; fi
export VENV="$RECIPE_HOME/.venv"
export PY="$VENV/bin/python"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$RECIPE_HOME/torch_ext}"
export RUN_DIR="$RECIPE_HOME/run"

# --- CUDA toolchain ---------------------------------------------------------------------------
# No fallback to /usr/local/cuda: it can point at another release. The first import builds the
# extension for the arch list in effect; changing TORCH_CUDA_ARCH_LIST later forces a full rebuild.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.1a}"
# CUDA first, so an older system nvcc never shadows the pinned toolkit.
export PATH="$CUDA_HOME/bin:$VENV/bin:$PATH"
unset PYTHONPATH   # tool shells sometimes export one for another environment

# --- serve settings ---------------------------------------------------------------------------
export HOST="${HOST:-127.0.0.1}"                             # 127.0.0.2 if 127.0.0.1:PORT is already taken
export PORT="${PORT:-8000}"
# Per-request context. FP16 KV is 28,672 bytes per token (28 layers x 2 KV heads x 128 x (K,V) x 2 bytes).
export MAX_SEQ_LEN="${MAX_SEQ_LEN:-262144}"
export CACHE_SIZE="${CACHE_SIZE:-$MAX_SEQ_LEN}"              # KV pool: multiple of 256, >= MAX_SEQ_LEN
export CACHE_MODE="${CACHE_MODE:-FP16}"
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-1}"                 # concurrent streams
export CHUNK_SIZE="${CHUNK_SIZE:-2048}"
# Sampling temperature used only when a client sends none. Client values always win.
export TEMPERATURE="${TEMPERATURE:-0.7}"

# --- MiniCPM5 speed settings (the measured winner on this host) -------------------------------
export MINICPM5_GRAPH="${MINICPM5_GRAPH:-1}"                 # whole-forward CUDA graph for the trunk
export EXL3_GRAPHS="${EXL3_GRAPHS:-0}"                       # must be 0 with MINICPM5_GRAPH=1 (read once at launch)
export EXL3_MOE_COOP_MIXEDK="${EXL3_MOE_COOP_MIXEDK:-1}"
export EXL3_MOE_COOP_SHARED="${EXL3_MOE_COOP_SHARED:-0}"     # shared-expert fold: not greedy-identical; no consistent gain here (see README)
export EXL3_MOE_MIXEDK_NOSYNC="${EXL3_MOE_MIXEDK_NOSYNC:-0}"
export EXL3_MOE_ROW_SILU="${EXL3_MOE_ROW_SILU:-0}"
export EXL3_DS3_ROUTER_FP32="${EXL3_DS3_ROUTER_FP32:-0}"
export EXL3_DSPARK_GRAPH="${EXL3_DSPARK_GRAPH:-1}"
export EXL3_DSPARK_SOLO_STREAM="${EXL3_DSPARK_SOLO_STREAM:-1}"   # drafter stands down while 2+ streams run
export EXL3_DSPARK_TOPK="${EXL3_DSPARK_TOPK:-64}"
export EXL3_DSPARK_MAX_VERIFY_ROWS="${EXL3_DSPARK_MAX_VERIFY_ROWS:-8}"
export EXL3_DSPARK_CONF="${EXL3_DSPARK_CONF:-0.5}"           # 0.5 on DGX Spark (GB10); 0.0 on RTX 4090
# shellcheck disable=SC2034  # read by serve.sh
MINICPM5_KNOBS=(MINICPM5_GRAPH EXL3_GRAPHS EXL3_MOE_COOP_MIXEDK EXL3_MOE_COOP_SHARED EXL3_MOE_MIXEDK_NOSYNC
                EXL3_MOE_ROW_SILU EXL3_DS3_ROUTER_FP32 EXL3_DSPARK_GRAPH EXL3_DSPARK_SOLO_STREAM
                EXL3_DSPARK_TOPK EXL3_DSPARK_MAX_VERIFY_ROWS EXL3_DSPARK_CONF)

# Curl for the server's API. The bearer header is added only when TABBY_API_KEY is set, and is never printed.
api_curl() {
  if [[ -n "${TABBY_API_KEY:-}" ]]; then curl -H "Authorization: Bearer $TABBY_API_KEY" "$@"; else curl "$@"; fi
}

# verify_runtime: the install is the pinned fork, the compiled extension loads, the MiniCPM5 and DSpark
# classes are registered, and the environment matches what the speed settings need. Called by setup.sh and serve.sh.
verify_runtime() {
  "$PY" - <<'PY'
import importlib.machinery, os, re, sys
import exllamav3, torch
from importlib.metadata import version
home = os.path.realpath(os.environ["RECIPE_HOME"])
problems = []

# 1. The package and the compiled extension come from the pinned fork, not from a stock wheel.
where = os.path.realpath(exllamav3.__file__)
if not where.startswith(home + os.sep):
    problems.append(f"exllamav3 imported from {where}, not from {home} (stock wheel or another venv?)")
ext = None
try:
    from exllamav3.ext import exllamav3_ext as ext   # the compiled module; exllamav3/ext.py binds it
except Exception as e:
    problems.append(f"exllamav3.ext.exllamav3_ext does not import: {type(e).__name__}: {e}")
if ext is not None:
    ext_file = getattr(ext, "__file__", "") or ""
    if not any(ext_file.endswith(s) for s in importlib.machinery.EXTENSION_SUFFIXES):
        problems.append("exllamav3_ext is not a compiled extension file (the build did not run)")
    for sym in ("CoopMK", "MoeRow"):   # the MoE kernels the MiniCPM5 path calls
        if not hasattr(ext, sym):
            problems.append(f"exllamav3_ext lacks {sym}: not the MiniCPM5 fork build")

# 2. Architectures: both classes must be in the fork's architecture table, and the graph module must import.
try:
    from exllamav3.architecture.architectures import get_architectures
    from exllamav3.architecture.minicpm5_moe import MiniCPM5MoEConfig, MiniCPM5MoEModel
    import exllamav3.architecture.qwen3_dspark as qd
    from exllamav3.architecture.qwen3_dspark import Qwen3DSparkModel
    if MiniCPM5MoEConfig.arch_string != "MiniCPM5MoEForCausalLM":
        problems.append(f"MiniCPM5MoEConfig.arch_string is {MiniCPM5MoEConfig.arch_string!r}")
    registered = []
    for v in get_architectures().values():
        registered.extend(v if isinstance(v, (list, tuple, set)) else [v])
    if MiniCPM5MoEModel not in registered:
        problems.append("MiniCPM5MoEForCausalLM is not registered in the architecture table")
    if Qwen3DSparkModel not in registered:
        problems.append("Qwen3DSparkModel is not registered in the architecture table")
    with open(qd.__file__, encoding="utf-8") as f:
        src = f.read()
    if re.search(r"block_size\s*!=\s*15", src):
        problems.append("qwen3_dspark.py still rejects block_size != 15; MiniCPM5 DSpark uses block_size 7")
except Exception as e:
    problems.append(f"architecture import failed: {type(e).__name__}: {e}")
try:
    from exllamav3.architecture import minicpm5_graph  # noqa: F401  (MINICPM5_GRAPH=1 path)
except Exception as e:
    problems.append(f"minicpm5_graph module missing: {type(e).__name__}: {e}")

# 3. Environment the speed settings depend on.
if os.environ.get("MINICPM5_GRAPH") == "1" and os.environ.get("EXL3_GRAPHS") != "0":
    problems.append("MINICPM5_GRAPH=1 needs EXL3_GRAPHS=0 in the environment (the C++ side reads it once)")
if not torch.cuda.is_available():
    problems.append("torch reports no CUDA device")
want = os.environ.get("CUDA_TAG", "")
if want and torch.version.cuda != want:
    problems.append(f"torch was built for CUDA {torch.version.cuda}, expected {want}")

if problems:
    print("RUNTIME CHECK FAIL")
    for p in problems:
        print(" -", p)
    sys.exit(1)
print(f"RUNTIME CHECK PASS: exllamav3 {version('exllamav3')} at {where}, torch {torch.__version__} "
      f"(CUDA {torch.version.cuda}), extension {os.path.basename(ext.__file__)}")
PY
}
