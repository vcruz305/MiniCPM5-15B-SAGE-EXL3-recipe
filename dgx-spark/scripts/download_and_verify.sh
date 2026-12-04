#!/usr/bin/env bash
# Download the pinned MiniCPM5 files from Hugging Face into $MODELS_DIR, then verify them against the
# SHA256SUMS files. Every payload file is checked. The .cache/huggingface bookkeeping lines are skipped:
# they record local download times and differ from host to host.
#   bash scripts/download_and_verify.sh            target pack QUANT, plus drafter subfolder DRAFT (unless off)
#   bash scripts/download_and_verify.sh --all      both target packs and both drafter subfolders
#   bash scripts/download_and_verify.sh --drafter  only drafter subfolder DRAFT
#   DRY_RUN=1 bash scripts/download_and_verify.sh  print the file plan; no network, no writes
# Pins are immutable, so there is no fallback to main: a revision that does not resolve stops the run.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"

die() { echo "DOWNLOAD FAIL: $*" >&2; exit 1; }

MODE="${1:-}"
case "$MODE" in
  ""|--all|--drafter) ;;
  *) die "unknown argument: $MODE (use --all or --drafter)" ;;
esac
if [[ "$MODE" == --drafter && "$DRAFT" == off ]]; then die "--drafter needs DRAFT=4.12bpw or DRAFT=3.17bpw"; fi
if [[ "${DRY_RUN:-0}" != 1 && ! -x "$PY" ]]; then die "run scripts/setup.sh first (it provides huggingface_hub and hf_xet)"; fi

# plan_files <sums> <prefix> <subdir or ""> : repo-relative payload paths for that pack (or drafter subfolder)
plan_files() {
  awk -v pre="$2/" -v sd="${3:+$3/}" '
    { p = substr($0, index($0, "  ") + 2) }
    index(p, "/.cache/") > 0 { next }
    index(p, pre) != 1 { next }
    { rel = substr(p, length(pre) + 1) }
    sd != "" && index(rel, sd) != 1 { next }
    { print rel }' "$1"
}

# verify_files <sums> <prefix> <subdir or "">: sha256sum -c over the same payload lines, run from $MODELS_DIR
verify_files() {
  local sums=$1 prefix=$2 subdir=$3 filt n
  filt=$(mktemp "${TMPDIR:-/tmp}/verify.XXXXXX")
  awk -v pre="$prefix/" -v sd="${subdir:+$subdir/}" '
    { p = substr($0, index($0, "  ") + 2) }
    index(p, "/.cache/") > 0 { next }
    index(p, pre) != 1 { next }
    sd != "" && index(substr(p, length(pre) + 1), sd) != 1 { next }
    { print }' "$sums" > "$filt"
  n=$(wc -l < "$filt" | tr -d ' ')
  if (( n == 0 )); then rm -f "$filt"; die "no payload lines for $prefix${subdir:+/$subdir} in $(basename "$sums")"; fi
  if ( cd "$MODELS_DIR" && sha256sum -c --quiet "$filt" ); then
    echo "VERIFY PASS: $n files match $(basename "$sums") ($prefix${subdir:+/$subdir})"
    rm -f "$filt"
  else
    rm -f "$filt"
    die "files under $MODELS_DIR differ from $(basename "$sums") ($prefix${subdir:+/$subdir})"
  fi
}

# fetch_one <repo> <rev> <local_dir> <sums> <prefix> <subdir or "">
fetch_one() {
  local repo=$1 rev=$2 local_dir=$3 sums=$4 prefix=$5 subdir=$6 list n
  list=$(mktemp "${TMPDIR:-/tmp}/plan.XXXXXX")
  plan_files "$sums" "$prefix" "$subdir" > "$list"
  n=$(wc -l < "$list" | tr -d ' ')
  echo "plan: $repo @ ${rev:0:12}: $n payload files -> $local_dir${subdir:+/$subdir}"
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    sed 's/^/  /' "$list" | head -n 4
    rm -f "$list"
    return 0
  fi
  mkdir -p "$local_dir"
  HF_XET_HIGH_PERFORMANCE=1 HF_HUB_ENABLE_HF_TRANSFER=0 "$PY" - "$repo" "$rev" "$local_dir" "$list" <<'PY'
import sys
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import RevisionNotFoundError
repo, rev, local_dir, listing = sys.argv[1:5]
patterns = [line.strip() for line in open(listing) if line.strip()]
try:
    HfApi().model_info(repo, revision=rev)
except RevisionNotFoundError:
    sys.exit(f"pinned revision {rev} of {repo} does not resolve; refusing to fall back to another revision")
snapshot_download(repo_id=repo, revision=rev, local_dir=local_dir, max_workers=8, allow_patterns=patterns)
print(f"downloaded {len(patterns)} files of {repo} @ {rev[:12]} to {local_dir}")
PY
  rm -f "$list"
  verify_files "$sums" "$prefix" "$subdir"
}

# Disk: the 5.03 pack is 9.31 GiB, the 2.86 pack 5.58 GiB, both drafter subfolders together 0.57 GiB.
check_disk() {  # check_disk <GiB needed>
  mkdir -p "$MODELS_DIR"
  local free_gib
  free_gib=$(df -Pk "$MODELS_DIR" | awk 'NR==2 {print int($4 / 1048576)}')
  (( free_gib >= $1 )) || die "need $1 GiB free under $MODELS_DIR, have $free_gib GiB"
}

run_pack() {  # run_pack <5.03bpw|2.86bpw>
  select_quant "$1" || die "bad quant $1"
  local need_gib=7
  if [[ "$1" == 5.03bpw ]]; then need_gib=11; fi
  if [[ "${DRY_RUN:-0}" != 1 ]]; then check_disk "$need_gib"; fi
  fetch_one "$PACK_REPO" "$PACK_REV" "$MODELS_DIR/$PACK_NAME" "$RECIPE_ROOT/$SUMS_PACK" "$PACK_NAME" ""
}

run_drafter() {  # run_drafter <4.12bpw|3.17bpw>
  if [[ "${DRY_RUN:-0}" != 1 ]]; then check_disk 2; fi
  fetch_one "$DRAFT_REPO" "$DRAFT_REV" "$MODELS_DIR/$DRAFT_NAME" "$RECIPE_ROOT/$SUMS_DRAFT" "$DRAFT_NAME" "$1"
}

if [[ "$MODE" == --all ]]; then
  run_pack 5.03bpw
  run_pack 2.86bpw
  run_drafter 4.12bpw
  run_drafter 3.17bpw
elif [[ "$MODE" == --drafter ]]; then
  run_drafter "$DRAFT"
else
  run_pack "$QUANT"
  if [[ "$DRAFT" != off ]]; then run_drafter "$DRAFT"; fi
fi

# Verification runs after each download, from the checksum files. Packs and drafter are then complete.
echo "DOWNLOAD AND VERIFY DONE"
