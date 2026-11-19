#!/usr/bin/env bash
# E3 W dev pod (research/plans/2026-11-17-fa-e3-scenarios.md rev 2, Task 3 Step 6; E3's own pod session, no sharing with
# E1). Launched by selfdoubt/pod_launch.sh with PLAN=scripts/fa_e3_plan.env; NOT launched without the user's own line in
# the Executor pane. MODE=dev: for every E1-gated instruct model (fa_e3.gated_models, registry order), all 8 E3 arms on
# W through fa_e3.py dev on cuda (free generation + answer step), resumable per row, deadline-bounded.
# The setup (install, pinned config/tokenizer bundle, ungated mirror shards checked against the official LFS shas) is
# copied from scripts/fa_e1_pod.sh, which is not changed.
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false FA_ALLOW_DOWNLOAD=1
cd "$(dirname "$0")/.."
MODE="${MODE:-dev}"; RUN_S="${RUN_S:-1500}"; SELF_STOP_S="${SELF_STOP_S:-}"; PY="${PYTHON:-python}"
OUT="${OUT:-runs/fa_e3/S58}"; FREEZE_FILE="${FREEZE_FILE:-runs/fa_e3/freeze.json}"; FREEZE_SHA="${FREEZE_SHA:-}"
WEIGHTS="${WEIGHTS:-/root/weights}"
mkdir -p "$OUT"; rm -f "$OUT/pod.done"
T0=$(date +%s); DEADLINE=$(( T0 + RUN_S ))
trap 'rc=$?; echo "exit=$rc mode=$MODE at $(date -u +%FT%TZ) total_s=$(( $(date +%s) - T0 ))" > "$OUT/pod.done"' EXIT
log() { echo "$(date -u +%T) $*" | tee -a "$OUT/pod.log"; }
left() { echo $(( DEADLINE - $(date +%s) )); }
sha() { sha256sum "$1" | cut -d' ' -f1; }
log "fa_e3 pod; mode $MODE; run budget $RUN_S s; self-stop ${SELF_STOP_S:-none} s"

declare -A MIRROR=(
  [llama3b]="unsloth/Llama-3.2-3B-Instruct@006f5dcd1393c3add266de40994ba96225e9689d"
  [gemma4b]="unsloth/gemma-3-4b-it@bf46152c47f5dd20b896357cb51abc4c03b8ee8c"
  [llama8b]="unsloth/Llama-3.1-8B-Instruct@4699cc75b550f9c6f3173fb80f4703b62d946aa5"
  [llama3b_base]="unsloth/Llama-3.2-3B@d4446454d87d51aa42e1fb174f25acc5f8762331"
  [llama1b]="unsloth/Llama-3.2-1B-Instruct@5a8abab4a5d6f164389b1079fb721cfab8d7126c"
  [gemma1b]="unsloth/gemma-3-1b-it@5b11413a10db4e486ef16a20101fd028f8f2499c" )
declare -A SHARDS=(
  [llama3b]="model-00001-of-00002.safetensors:13cbd6d16e927a0c5bad54102514e6e18b4a47b3a6eb911e39d678d328d19f55 model-00002-of-00002.safetensors:7b770216613ac5c34d7c54bdff1fa616bc4e338a9d0b20af6303e48c295ee23c"
  [gemma4b]="model-00001-of-00002.safetensors:eb5fd5e97ddd07b56778733e9653c07312529cb00980a318fc3e1c4e3b5a8f1f model-00002-of-00002.safetensors:fdde0e5aa5ced0fa203b3d50f4ab78168b7e3a3e08c6349f5cc9326666e1bb13"
  [llama8b]="model-00001-of-00004.safetensors:2b1879f356aed350030bb40eb45ad362c89d9891096f79a3ab323d3ba5607668 model-00002-of-00004.safetensors:09d433f650646834a83c580877bd60c6d1f88f7755305c12576b5c7058f9af15 model-00003-of-00004.safetensors:fc1cdddd6bfa91128d6e94ee73d0ce62bfcdb7af29e978ddcab30c66ae9ea7fa model-00004-of-00004.safetensors:92ecfe1a2414458b4821ac8c13cf8cb70aed66b5eea8dc5ad9eeb4ff309d6d7b"
  [llama3b_base]="model-00001-of-00002.safetensors:584d8d3e3f82f7964955174dfe5e3b1cf117a9d859f022cfdf7fcb884856e002 model-00002-of-00002.safetensors:4719a04514ec2f060240711b7c33ab21187cac730ecaba3040b7a0fd95a9cefb"
  [llama1b]="model.safetensors:1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f"
  [gemma1b]="model.safetensors:3d4ef8d71c14db7e448a09ebe891cfb6bf32c57a9b44499ae0d1c098e48516b6" )

S58_FILES=""; [ "$MODE" = s58 ] && S58_FILES="$FREEZE_FILE runs/fa_e3/prompts58.sha256.json runs/fa_e1/rows58.sha256.json"
for f in scripts/fa_e1.py scripts/fa_e1_cases.py scripts/fa_screen.py scripts/exp51_engine.py scripts/exp51_common.py \
         scripts/exp55_prompts.py memctl/analysis/families.py memctl/analysis/grade51.py scripts/fa_e3.py \
         runs/fa_e1/stage0_summary.json runs/fa_e1/rows58.jsonl runs/exp55/rows_W.jsonl runs/exp54/cases54.jsonl \
         runs/exp51/cases51_counts.json runs/exp54/freeze.json runs/fa_e3/layouts_W.json \
         $S58_FILES; do test -e "$f" || { log "missing $f"; exit 3; }; done
(cd runs/fa_e1 && sha256sum -c --quiet pod_files.sha256) || { log "bundled pinned files: sha mismatch"; exit 3; }

if [ -n "$SELF_STOP_S" ]; then
  nohup setsid bash -c "sleep $SELF_STOP_S; echo \"\$(date -u +%T) self-stop\" >> '$OUT/pod.log'; \
    for kv in \$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)='); do export \"\$kv\"; done; \
    if command -v runpodctl >/dev/null && [ -n \"\${RUNPOD_POD_ID:-}\" ]; then runpodctl remove pod \"\$RUNPOD_POD_ID\" \
    || runpodctl stop pod \"\$RUNPOD_POD_ID\"; else echo 'STOP BY HAND' >> '$OUT/pod.log'; fi" \
    > "$OUT/watchdog.log" 2>&1 < /dev/null &
  log "self-stop watchdog armed at +$SELF_STOP_S s"
fi
until nvidia-smi >/dev/null 2>&1; do [ $(( $(date +%s) - T0 )) -lt 120 ] || { log "no GPU"; exit 4; }; sleep 5; done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$OUT/pod.log"
TORCH_VERSION=$($PY -c "import torch; print(torch.__version__)"); echo "torch==${TORCH_VERSION}" > "$OUT/constraints.txt"
timeout 900 $PY -m pip install -q -c "$OUT/constraints.txt" "transformers==5.17.0" accelerate "huggingface_hub[hf_xet]" \
  numpy safetensors scikit-learn scipy 2>&1 | tail -3
$PY -c "import transformers; assert transformers.__version__ == '5.17.0'" || { log "install check failed"; exit 4; }
$PY -m pip freeze 2>/dev/null > "$OUT/env.txt" || true
log "install done at +$(( $(date +%s) - T0 )) s"
export PYTHONPATH=$PWD:$PWD/scripts MALLOC_ARENA_MAX=2 HF_ENABLE_PARALLEL_LOADING=false

weights() {  # weights <key>: prints the local dir for a gated model (bundled files + checked mirror shards), else ""
  local k="$1"
  [ -n "${MIRROR[$k]:-}" ] || { echo ""; return 0; }
  local d="$WEIGHTS/$k"; mkdir -p "$d"; cp --update=none runs/fa_e1/pod_files/$k/* "$d/"
  local repo="${MIRROR[$k]%@*}" rev="${MIRROR[$k]#*@}"
  for x in ${SHARDS[$k]}; do
    local f="${x%%:*}" want="${x#*:}" try
    for try in 1 2; do
      if [ -s "$d/$f" ] && [ "$(cat "$d/.$f.ok" 2>/dev/null)" = "$(stat -Lc %s "$d/$f")" ]; then break; fi
      if [ -s "$d/$f" ] && [ "$(sha "$d/$f")" = "$want" ]; then stat -Lc %s "$d/$f" > "$d/.$f.ok"; break; fi
      rm -f "$d/$f" "$d/.$f.ok"
      [ "$try" = 2 ] && { echo "sha mismatch $k $f after a re-fetch" >&2; return 6; }
      $PY -c "import huggingface_hub as h; h.hf_hub_download('$repo', '$f', revision='$rev', local_dir='$d')" >&2 || return 6
    done
  done
  echo "$d"
}
filt() { grep -vE "Warning|warn\(|\[transformers\]|Loading weights"; }
RC=0
if [ "$MODE" = s58 ]; then
  # seed 58 under the committed E3 freeze: arm-major drop order (fa_e3.S58_ORDER), models in freeze order
  FZ="$FREEZE_FILE"
  [ -n "${FREEZE_SHA:-}" ] && [ "$(sha "$FZ")" = "$FREEZE_SHA" ] || { log "E3 freeze sha mismatch (or FREEZE_SHA unset)"; exit 3; }
  MODELS=$($PY -c "import json; print(' '.join(json.load(open('$FZ'))['models']))")
  ARMS=$($PY -c "import sys; sys.path[:0]=['scripts','.']; import fa_e3; print(' '.join(fa_e3.S58_ORDER))")
  log "S58 models: $MODELS; arms: $ARMS"
  for a in $ARMS; do
    for k in $MODELS; do
      [ "$(left)" -gt 300 ] || { log "skipping $k $a: $(left) s left"; RC=8; continue; }
      W=$(weights "$k") || { log "weights $k failed"; RC=6; continue; }
      set +e; timeout "$(( $(left) - 30 ))" $PY -u scripts/fa_e3.py run --model "$k" --arms "$a" --device cuda \
        --freeze "$FZ" ${W:+--weights "$W"} --deadline-s "$(( $(left) - 240 ))" 2>&1 | filt | tee -a "$OUT/$k.log"
      rc=${PIPESTATUS[0]}; set -e
      log "$k $a rc $rc at +$(( $(date +%s) - T0 )) s"
      [ "$rc" = 0 ] || RC=$rc
    done
  done
  log "pod done at +$(( $(date +%s) - T0 )) s (rc $RC): copy back $OUT"
  exit $RC
fi
[ "$MODE" = dev ] || { log "unknown MODE $MODE"; exit 2; }
MODELS=$($PY -c "import sys; sys.path[:0]=['scripts','.']; import fa_e3; print(' '.join(fa_e3.gated_models()))")
log "models: $MODELS"
for k in $MODELS; do
  [ "$(left)" -gt 300 ] || { log "skipping $k: $(left) s left"; RC=8; continue; }
  W=$(weights "$k") || { log "weights $k failed"; RC=6; continue; }
  set +e; timeout "$(( $(left) - 30 ))" $PY -u scripts/fa_e3.py dev --model "$k" --device cuda ${W:+--weights "$W"} --layouts runs/fa_e3/layouts_W.json \
    2>&1 | filt | tee -a "$OUT/$k.log"; rc=${PIPESTATUS[0]}; set -e
  log "$k dev rc $rc at +$(( $(date +%s) - T0 )) s"
  [ "$rc" = 0 ] || RC=$rc
done
log "pod done at +$(( $(date +%s) - T0 )) s (rc $RC): copy back $OUT"
exit $RC
