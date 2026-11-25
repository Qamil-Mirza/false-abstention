#!/usr/bin/env bash
# E9 held-out follow-up pod (llama3b, gemma4b; amended freeze a9331820 -> mech via scripts/fa_e9_mechwrap.py, Advisor ruling (i)). Copy of scripts/fa_e9_pod.sh:
# E9 pod (research/plans/2026-11-24-fa-trigger-dissection.md, Task 7): one stage (STAGE=devA / devB / heldout) under its
# committed freeze (FREEZE_SHA checked here; no git on the pod): every arm the freeze lists, per model in E9_MODELS,
# through E1's run_free (greedy, max_new 256); devA also runs the occlusion read-out (ATTR=1). Setup copied from
# scripts/fa_e8b_pod.sh (unchanged). NOT launched without the user's own line in the Executor pane.
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false FA_ALLOW_DOWNLOAD=1
cd "$(dirname "$0")/.."
MODE="${MODE:-run}"; RUN_S="${RUN_S:-1500}"; SELF_STOP_S="${SELF_STOP_S:-}"; PY="${PYTHON:-python}"
OUT="${OUT:-runs/fa_e9/pod}"; STAGE="${STAGE:-devA}"; ATTR="${ATTR:-0}"; MECH="${MECH:-0}"
E9_MODELS="${E9_MODELS:-qwen3b}"
WEIGHTS="${WEIGHTS:-/root/weights}"
mkdir -p "$OUT"; rm -f "$OUT/pod.done"
T0=$(date +%s); DEADLINE=$(( T0 + RUN_S ))
trap 'rc=$?; echo "exit=$rc mode=$MODE at $(date -u +%FT%TZ) total_s=$(( $(date +%s) - T0 ))" > "$OUT/pod.done"' EXIT
log() { echo "$(date -u +%T) $*" | tee -a "$OUT/pod.log"; }
left() { echo $(( DEADLINE - $(date +%s) )); }
sha() { sha256sum "$1" | cut -d' ' -f1; }
log "fa_e9 pod; stage $STAGE; attr $ATTR; models $E9_MODELS; mode $MODE; run budget $RUN_S s; self-stop ${SELF_STOP_S:-none} s"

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

for f in scripts/fa_e1.py scripts/fa_screen.py scripts/exp51_engine.py scripts/exp51_common.py scripts/fa_a3.py scripts/exp55_prompts.py \
         scripts/fa_e8a.py scripts/fa_e8b.py scripts/fa_e9.py scripts/fa_e9_prompts.py scripts/fa_e9_attr.py scripts/fa_e9_mech.py scripts/fa_e9_mechwrap.py scripts/fa_e3.py scripts/exp51_cases.py scripts/fa_e1_cases.py cache/fa_e8a/squad.json cache/fa_e8a/musique.json memctl/analysis/families.py memctl/analysis/grade51.py runs/exp55/rows_W.jsonl \
         runs/exp54/cases54.jsonl runs/exp51/cases51_counts.json runs/exp54/freeze.json; do
  test -e "$f" || { log "missing $f"; exit 3; }; done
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
[ "$MODE" = run ] || { log "unknown MODE $MODE"; exit 2; }
FZ="${FREEZE_FILE:-runs/fa_e9/freeze_$STAGE.json}"
test -e "$FZ" || { log "missing $FZ"; exit 3; }
[ -n "${FREEZE_SHA:-}" ] && [ "$(sha "$FZ")" = "$FREEZE_SHA" ] || { log "E9 freeze sha mismatch (or unset)"; exit 3; }
# the launcher copies back one directory ($OUT): the gen root lives under it, linked from runs/fa_e9/gen
# (locally: move $OUT/fa_e9_gen -> runs/fa_e9/gen after the copy-back)
mkdir -p "$OUT/fa_e9_gen" "$OUT/fa_e9_mech" runs/fa_e9
[ -e runs/fa_e9/gen ] || ln -s "$PWD/$OUT/fa_e9_gen" runs/fa_e9/gen
[ -e runs/fa_e9/mech ] || ln -s "$PWD/$OUT/fa_e9_mech" runs/fa_e9/mech
if [ "$ATTR" = 1 ]; then   # attribution timing first (Advisor 2026-11-24): measured seconds per pass, projected total
  W=$(weights qwen3b) || { log "weights qwen3b failed"; exit 6; }
  set +e; timeout 600 $PY -u scripts/fa_e9.py attr-probe --freeze "$FZ" --model qwen3b --device cuda --no-git-check \
    ${W:+--weights "$W"} --deadline-s "$(left)" 2>&1 | filt | tee "$OUT/attr_probe.json.log" | tail -1 > "$OUT/attr_probe.json"
  set -e
  log "attribution probe: $(cat "$OUT/attr_probe.json" | head -c 400)"
fi
for k in $E9_MODELS; do
  [ "$(left)" -gt 300 ] || { log "skipping $k: $(left) s left"; RC=8; continue; }
  W=$(weights "$k") || { log "weights $k failed"; RC=6; continue; }
  set +e; timeout "$(( $(left) - 30 ))" $PY -u scripts/fa_e9.py run --freeze "$FZ" --model "$k" --device cuda --no-git-check \
    ${W:+--weights "$W"} --deadline-s "$(( $(left) - 240 ))" 2>&1 | filt | tee -a "$OUT/$k.log"
  rc=${PIPESTATUS[0]}; set -e
  log "$k rc $rc at +$(( $(date +%s) - T0 )) s"
  [ "$rc" = 0 ] || RC=$rc
  if [ "$MECH" = 1 ] && [ "$rc" = 0 ] && [ "$k" != qwen3b_base ]; then   # held-out stage 2 mechanism parts (spec §5)
    [ "$(left)" -gt 300 ] || { log "skipping mech $k: $(left) s left"; RC=8; continue; }
    set +e; timeout "$(( $(left) - 60 ))" $PY -u scripts/fa_e9_mechwrap.py mech --freeze "$FZ" --model "$k" --device cuda \
      --no-git-check ${W:+--weights "$W"} 2>&1 | filt | tee -a "$OUT/$k.mech.log"
    rc=${PIPESTATUS[0]}; set -e
    log "$k mech rc $rc at +$(( $(date +%s) - T0 )) s"
    [ "$rc" = 0 ] || RC=$rc
  fi
  if [ "$ATTR" = 1 ] && [ "$k" = qwen3b ] && [ "$rc" = 0 ]; then
    [ "$(left)" -gt 300 ] || { log "skipping attribution: $(left) s left"; RC=8; continue; }
    set +e; timeout "$(( $(left) - 60 ))" $PY -u scripts/fa_e9.py attr --freeze "$FZ" --model qwen3b --device cuda \
      --no-git-check ${W:+--weights "$W"} --deadline-s "$(( $(left) - 300 ))" 2>&1 | filt | tee -a "$OUT/attr.log"
    rc=${PIPESTATUS[0]}; set -e
    cp -f runs/fa_e9/attribution_W.json "$OUT/" 2>/dev/null || true
    log "attribution rc $rc at +$(( $(date +%s) - T0 )) s"
    [ "$rc" = 0 ] || RC=$rc
  fi
done
log "pod done at +$(( $(date +%s) - T0 )) s (rc $RC): copy back $OUT"
exit $RC
