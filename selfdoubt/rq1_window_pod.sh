#!/usr/bin/env bash
# selfdoubt §58 RQ1 decision-window pod: vLLM resampling from token-exact prefixes (selfdoubt/rq1_window.py), GSM8K
# DEV only. Launched by selfdoubt/pod_launch.sh with PLAN=selfdoubt/plans/rq1_<stub|full>.env. The Executor needs the
# user's own approval line in its pane before any launch.
#   STEP=stub: the full-size stub. The real command (N = 20, max_tokens 16384, both runs) on the first STUB_ITEMS items
#              of the frozen list, deadline-bounded; then the SAME command again (resume test: it must report the
#              stored keys as done and run only the rest); then `quote` writes $OUT/quote.json.
#   STEP=full: every item, deadline-bounded and resumable; then `report` (dev summary).
#   ENGINE=plan PYTHON=<venv python> ...   # $0 rehearsal: no watchdog/GPU/install/download; runs check/verify/plan only
# Order: preflight (files, shas, dev-only) -> self-stop watchdog -> GPU -> hub + background download -> vLLM install ->
# check (references token-exact, scorer path) -> generation -> quote / report. The run refuses to resume a store whose
# run_meta has another item-list sha, N or max_tokens; `report` gives a verdict only when every planned key is present.
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1 HF_HUB_DISABLE_PROGRESS_BARS=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 TOKENIZERS_PARALLELISM=false
cd "$(dirname "$0")/.."
ENGINE="${ENGINE:-vllm}"; STEP="${STEP:-stub}"; RUN_S="${RUN_S:-1500}"; SELF_STOP_S="${SELF_STOP_S:-}"
OUT="${OUT:-runs/selfdoubt/rq1/stub}"; PY="${PYTHON:-python}"; USD_H="${USD_H:-0.59}"
STUB_ITEMS="${STUB_ITEMS:-6}"; STUB_GEN_S="${STUB_GEN_S:-900}"; RESUME_S="${RESUME_S:-240}"; MAXTOK="${MAXTOK:-16384}"
ITEMS_SHA="${ITEMS_SHA:-}"; PREREG_COMMIT="${PREREG_COMMIT:-}"   # the §58 pre-registration commit (run_meta)
mkdir -p "$OUT"; rm -f "$OUT/pod.done"
T0=$(date +%s); DEADLINE=$(( T0 + RUN_S ))
trap 'rc=$?; echo "exit=$rc engine=$ENGINE step=$STEP at $(date -u +%FT%TZ) total_s=$(( $(date +%s) - T0 ))" > "$OUT/pod.done"' EXIT
log() { echo "$(date -u +%T) $*" | tee -a "$OUT/pod.log"; }
left() { echo $(( DEADLINE - $(date +%s) )); }
log "selfdoubt rq1 pod; step $STEP; out $OUT; engine $ENGINE; run budget $RUN_S s; self-stop ${SELF_STOP_S:-none} s"
case "$STEP" in stub|full) ;; *) log "STEP must be stub or full"; exit 3 ;; esac

VLLM_PIN="vllm==0.11.0"; TF_PIN="transformers==4.57.1"; HUB_PIN="huggingface_hub[hf_xet]<1.0"
M17="Qwen/Qwen3-1.7B"; R17="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SPLIT_SHA=c9e99ab227e45d10298d91d4f0a17e150cfefa3a24d872555a2330c7d9392703
REF=runs/selfdoubt/s0c_pod1/dev/full/Qwen3-1.7B/gen.jsonl
REF_SHA=2d446a5160527f95bb084a46875ff7e478e786569ff42928116befd01fd30376
ITEMS=selfdoubt/frozen/rq1_items.json

for f in selfdoubt/__init__.py selfdoubt/common.py selfdoubt/engines.py selfdoubt/scoring.py selfdoubt/stage0_report.py \
         selfdoubt/stage0_run.py selfdoubt/rq1_window.py selfdoubt/vendor/interrupt_lrm/__init__.py \
         selfdoubt/vendor/interrupt_lrm/prompt_utils_qwen.py selfdoubt/vendor/interrupt_lrm/math_utils.py \
         selfdoubt/vendor/interrupt_lrm/math_parsing_util.py \
         selfdoubt/vendor/interrupt_lrm/prompts/intervene/wo_prompt_guidance.json \
         runs/selfdoubt/split.json "$REF" "$ITEMS"; do
  test -e "$f" || { log "missing $f"; exit 3; }; done
sha() { sha256sum "$1" | cut -d' ' -f1; }
[ "$(sha runs/selfdoubt/split.json)" = "$SPLIT_SHA" ] || { log "split.json sha mismatch"; exit 3; }
[ "$(sha "$REF")" = "$REF_SHA" ] || { log "reference store sha mismatch"; exit 3; }
[ -n "$ITEMS_SHA" ] && [ "$(sha "$ITEMS")" = "$ITEMS_SHA" ] || { log "item list sha mismatch (or ITEMS_SHA unset)"; exit 3; }
[ "$(sha selfdoubt/vendor/interrupt_lrm/prompts/intervene/wo_prompt_guidance.json)" = \
  c8c2eff691410da2e3cd8216186107465d921bf6d7c7e06185b9eb232fe7ca42 ] || { log "wo wrapper sha mismatch"; exit 3; }
# every item (main and control) must be GSM8K dev (stdlib only, before any install)
python3 - "$ITEMS" <<'PY' | tee -a "$OUT/pod.log" || { log "item list is not all GSM8K dev"; exit 3; }
import json, sys
dev = set(json.load(open("runs/selfdoubt/split.json"))["dev"]["gsm8k"])
il = json.load(open(sys.argv[1]))
ids = [e["item_id"] for e in il["items"] + il["control"]]
assert ids and all(i in dev for i in ids), "item outside GSM8K dev"
print(f"items ok: {len(il['items'])} main + {len(il['control'])} control, all GSM8K dev")
PY

if [ "$ENGINE" = plan ]; then
  log "plan: no watchdog, GPU, install or download; runner $PY"
  SNAP=PLAN17
else
  if [ -n "$SELF_STOP_S" ]; then
    nohup setsid bash -c "sleep $SELF_STOP_S; echo \"\$(date -u +%T) self-stop\" >> '$OUT/pod.log'; \
      for kv in \$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)='); do export \"\$kv\"; done; \
      if command -v runpodctl >/dev/null && [ -n \"\${RUNPOD_POD_ID:-}\" ]; then runpodctl remove pod \"\$RUNPOD_POD_ID\" \
      || runpodctl stop pod \"\$RUNPOD_POD_ID\"; else echo 'STOP BY HAND' >> '$OUT/pod.log'; fi" \
      > "$OUT/watchdog.log" 2>&1 < /dev/null &
    log "self-stop watchdog armed at +$SELF_STOP_S s (runpodctl $(command -v runpodctl || echo MISSING))"
  fi
  until nvidia-smi >/dev/null 2>&1; do [ $(( $(date +%s) - T0 )) -lt 120 ] || { log "no GPU"; exit 4; }; sleep 5; done
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$OUT/pod.log"
  TORCH_VERSION=$($PY -c "import torch; print(torch.__version__.split('+')[0])"); echo "torch==${TORCH_VERSION}" > "$OUT/constraints.txt"
  [ "$TORCH_VERSION" = 2.8.0 ] || { log "image torch $TORCH_VERSION != 2.8.0 (vLLM 0.11.0 pins 2.8.0)"; exit 4; }
  timeout 300 $PY -m pip install -q -c "$OUT/constraints.txt" "$HUB_PIN" 2>&1 | tail -2
  ( timeout 900 $PY -c "import huggingface_hub as h; print(h.snapshot_download('$M17', revision='$R17', \
allow_patterns=['*.json','*.safetensors','*.txt','tokenizer*','merges.txt','vocab.json']))" > "$OUT/snap17.path" \
    2> "$OUT/snap17.err"; echo $? > "$OUT/snap17.rc" ) &
  log "download started; installing $VLLM_PIN $TF_PIN"
  timeout 900 $PY -m pip install -q -c "$OUT/constraints.txt" "$VLLM_PIN" "$TF_PIN" "$HUB_PIN" \
    latex2sympy2==1.9.1 word2number==1.1 pyarrow numpy 2>&1 | tail -3
  $PY -c "import vllm, transformers, torch; assert vllm.__version__ == '0.11.0', vllm.__version__; \
assert transformers.__version__ == '4.57.1'; assert torch.__version__.startswith('2.8.0'); print(vllm.__version__, transformers.__version__, torch.__version__)" \
    | tee -a "$OUT/pod.log" || { log "install check failed"; exit 4; }
  $PY -m pip freeze 2>/dev/null | grep -iE "^(vllm|torch|transformers|xformers|flashinfer|tokenizers|huggingface|hf.xet|latex2sympy2|antlr4|sympy)" > "$OUT/env.txt" || true
  log "install done at +$(( $(date +%s) - T0 )) s"
fi

# references token-exact and the scorer path, BEFORE the paid generation (a failure stops the pod with nothing run)
set +e
$PY -u selfdoubt/rq1_window.py check 2>&1 | tee -a "$OUT/pod.log"; ck=${PIPESTATUS[0]}
set -e
[ "$ck" = 0 ] || { log "check failed (rc $ck)"; exit 4; }

if [ "$ENGINE" = plan ]; then
  $PY -u selfdoubt/rq1_window.py plan 2>&1 | tee -a "$OUT/pod.log"
  log "plan done"; exit 0
fi
until [ -s "$OUT/snap17.rc" ]; do [ "$(left)" -gt 60 ] || { log "download not done in time"; exit 6; }; sleep 3; done
[ "$(cat "$OUT/snap17.rc")" = 0 ] || { log "snapshot failed: $(tail -2 "$OUT/snap17.err")"; exit 6; }
SNAP=$(tail -1 "$OUT/snap17.path")
log "setup done at +$(( $(date +%s) - T0 )) s; snapshot $SNAP"

gen() {  # gen <deadline_s> <timeout_s> [extra args]
  local dl="$1" to="$2"; shift 2
  set +e
  timeout "$to" $PY -u selfdoubt/rq1_window.py run --engine vllm --snapshot "$SNAP" --out "$OUT/run" \
    --max-tokens "$MAXTOK" --deadline-s "$dl" ${PREREG_COMMIT:+--prereg-commit "$PREREG_COMMIT"} "$@" 2>&1 | tee -a "$OUT/run.log" \
    | grep -vE "^(INFO|DEBUG|WARNING|\(EngineCore)"; local rc=${PIPESTATUS[0]}
  set -e
  return $rc
}
RC=0
if [ "$STEP" = stub ]; then
  guard=$(( $(left) - 60 ))
  dl=$(( STUB_GEN_S < guard - RESUME_S - 120 ? STUB_GEN_S : guard - RESUME_S - 120 ))
  [ "$dl" -gt 120 ] || { log "no time left for the stub ($dl s)"; exit 8; }
  log "stub generation: first $STUB_ITEMS items, deadline $dl s"
  set +e; gen "$dl" "$(( dl + 300 ))" --first-items "$STUB_ITEMS"; rc1=$?; set -e
  log "stub generation rc $rc1 (9 = stopped at the deadline, resumable)"
  guard=$(( $(left) - 60 ))
  if [ "$guard" -gt 150 ]; then
    rs=$(( RESUME_S < guard - 60 ? RESUME_S : guard - 60 ))
    log "resume test: the same command again, deadline $rs s"
    set +e; gen "$rs" "$(( rs + 240 ))" --first-items "$STUB_ITEMS"; rc2=$?; set -e
    grep -E "already done" "$OUT/run.log" | tail -2 | tee -a "$OUT/pod.log"
    log "resume rc $rc2"
  else
    log "no time for the resume test ($guard s)"
  fi
  $PY -u selfdoubt/rq1_window.py quote --res "$OUT/run" --usd-per-hour "$USD_H" 2>&1 | tee -a "$OUT/pod.log" || RC=5
else
  guard=$(( $(left) - 60 ))
  [ "$guard" -gt 300 ] || { log "no time left to run ($guard s)"; exit 8; }
  log "full generation: guard $guard s"
  set +e; gen "$(( guard - 180 ))" "$guard"; rc1=$?; set -e
  log "full generation rc $rc1"
  [ "$rc1" = 0 ] || RC=$rc1
  $PY -u selfdoubt/rq1_window.py report --res "$OUT/run" 2>&1 | tee -a "$OUT/pod.log" || { [ "$RC" != 0 ] || RC=5; }
fi
log "pod done at +$(( $(date +%s) - T0 )) s (rc $RC): copy back $OUT"
exit $RC
