#!/usr/bin/env bash
# E9 A7 pod (research/plans/2026-11-25-fa-e9-a7-base-7b-split.md): W dev only; qwen3b, qwen3b_base, qwen7b; analyse per model,
# then report, under the committed A7 freeze (FREEZE_SHA checked here). Setup as scripts/fa_e9_pod.sh (not edited).
# NOT launched without the user's own line in the Executor pane.
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false FA_ALLOW_DOWNLOAD=1
cd "$(dirname "$0")/.."
MODE="${MODE:-run}"; RUN_S="${RUN_S:-1500}"; SELF_STOP_S="${SELF_STOP_S:-}"; PY="${PYTHON:-python}"
OUT="${OUT:-runs/fa_e9_a7/pod}"
mkdir -p "$OUT"; rm -f "$OUT/pod.done"
export A7_OUT="$PWD/$OUT"
T0=$(date +%s); DEADLINE=$(( T0 + RUN_S ))
trap 'rc=$?; echo "exit=$rc mode=$MODE at $(date -u +%FT%TZ) total_s=$(( $(date +%s) - T0 ))" > "$OUT/pod.done"' EXIT
log() { echo "$(date -u +%T) $*" | tee -a "$OUT/pod.log"; }
left() { echo $(( DEADLINE - $(date +%s) )); }
sha() { sha256sum "$1" | cut -d' ' -f1; }
log "fa_e9 A7 pod; mode $MODE; run budget $RUN_S s; self-stop ${SELF_STOP_S:-none} s"
for f in scripts/fa_e9_a7.py scripts/fa_e9_a6.py scripts/fa_e9_a5.py scripts/fa_e1.py scripts/fa_e2_heads.py scripts/fa_e9.py scripts/fa_e9_report.py \
         scripts/exp55_prompts.py scripts/fa_e3.py memctl/analysis/grade51.py runs/fa_e2/freeze.json \
         research/plans/2026-11-25-fa-e9-a7-base-7b-split.md docs/superpowers/specs/2026-11-25-fa-a7-base-7b-split-design.md runs/fa_e9_a6/inputs.sha256 runs/fa_e9_a6/sample.json runs/exp55/rows_W.jsonl; do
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
filt() { grep -vE "Warning|warn\(|\[transformers\]|Loading weights"; }
[ "$MODE" = run ] || { log "unknown MODE $MODE"; exit 2; }
FZ=runs/fa_e9_a7/freeze.json
test -e "$FZ" || { log "missing $FZ"; exit 3; }
[ -n "${FREEZE_SHA:-}" ] && [ "$(sha "$FZ")" = "$FREEZE_SHA" ] || { log "A7 freeze sha mismatch (or unset)"; exit 3; }
RC=0
for step in "analyse --key qwen3b" "analyse --key qwen3b_base" "analyse --key qwen7b"; do
  [ "$(left)" -gt 240 ] || { log "skipping $step: $(left) s left"; RC=8; break; }
  set +e; timeout "$(( $(left) - 60 ))" $PY -u scripts/fa_e9_a7.py $step --device cuda --deadline-s "$(( $(left) - 180 ))" \
    2>&1 | filt | tee -a "$OUT/a7.log"
  rc=${PIPESTATUS[0]}; set -e
  log "$step rc $rc at +$(( $(date +%s) - T0 )) s"
  [ "$rc" = 0 ] || RC=$rc          # models are independent: a failed model does not stop the next
done
set +e; $PY -u scripts/fa_e9_a7.py report 2>&1 | filt | tail -40 > "$OUT/report.out"; set -e
log "report written; pod done at +$(( $(date +%s) - T0 )) s (rc $RC): copy back $OUT"
exit $RC
