#!/usr/bin/env bash
# E1 pod (research/plans/2026-11-16-fa-e1-curves.md Task 6; freeze runs/fa_e1/freeze.json). Launched by
# selfdoubt/pod_launch.sh with PLAN=scripts/fa_e1_plan.env; NOT launched without the user's second-account cap and own line in
# the Executor pane.
#   MODE=stub: W rows only (no S56): stage 0 for the 7-8B models (P1/P2/P0, 20 rows, batch 1); the frozen memory check
#              (gemma4b P1, qwen7b P1, qwen3b P1fs at full layout, step length); W first:16 timing for the smallest
#              model (granite2b P1), a largest model (llama8b P1, if its stage 0 passes) and the longest prompt
#              (qwen3b_base P1fs), each at its frozen layout -> quote.
#   MODE=run:  S56, every (model, arm) in the frozen drop order, deadline-bounded, resumable; FREEZE_FILE may name an
#              amendment (freeze_amend<N>.json) whose sha the runs record.
# Weights: ungated models from HF at the pinned revision; gated ones = bundled pinned config/tokenizer files +
# byte-identical safetensors from ungated mirrors, each shard's sha256 checked against the official LFS sha.
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false FA_ALLOW_DOWNLOAD=1
cd "$(dirname "$0")/.."
MODE="${MODE:-stub}"; RUN_S="${RUN_S:-1500}"; SELF_STOP_S="${SELF_STOP_S:-}"; PY="${PYTHON:-python}"
OUT="${OUT:-runs/fa_e1/pod}"; FREEZE_FILE="${FREEZE_FILE:-runs/fa_e1/freeze.json}"; FREEZE_SHA="${FREEZE_SHA:-}"
WEIGHTS="${WEIGHTS:-/root/weights}"
mkdir -p "$OUT"; rm -f "$OUT/pod.done"
T0=$(date +%s); DEADLINE=$(( T0 + RUN_S ))
trap 'rc=$?; echo "exit=$rc mode=$MODE at $(date -u +%FT%TZ) total_s=$(( $(date +%s) - T0 ))" > "$OUT/pod.done"' EXIT
log() { echo "$(date -u +%T) $*" | tee -a "$OUT/pod.log"; }
left() { echo $(( DEADLINE - $(date +%s) )); }
sha() { sha256sum "$1" | cut -d' ' -f1; }
log "fa_e1 pod; mode $MODE; freeze $FREEZE_FILE; run budget $RUN_S s; self-stop ${SELF_STOP_S:-none} s"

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

for f in scripts/fa_e1.py scripts/fa_e1_cases.py scripts/fa_screen.py scripts/exp51_engine.py scripts/exp51_common.py \
         scripts/exp55_prompts.py memctl/analysis/families.py memctl/analysis/grade51.py "$FREEZE_FILE" \
         runs/fa_e1/stage0_summary.json runs/fa_e1/rows56.jsonl runs/exp55/rows_W.jsonl runs/exp54/cases54.jsonl \
         runs/exp51/cases51_counts.json; do test -e "$f" || { log "missing $f"; exit 3; }; done
[ -n "$FREEZE_SHA" ] && [ "$(sha "$FREEZE_FILE")" = "$FREEZE_SHA" ] || { log "freeze sha mismatch (or FREEZE_SHA unset)"; exit 3; }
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

if [ "$MODE" = stub ]; then
  for k in qwen7b llama8b; do
    W=$(weights "$k") || { log "weights $k failed"; RC=6; continue; }
    set +e; timeout "$(( $(left) - 60 ))" $PY -u scripts/fa_e1.py stage0 --model "$k" --root "$OUT/stage0" --device cuda \
      ${W:+--weights "$W"} 2>&1 | filt | tee -a "$OUT/$k.log"; rc=${PIPESTATUS[0]}; set -e
    log "stage0 $k rc $rc at +$(( $(date +%s) - T0 )) s"
  done
  # the pod-local gate file: the laptop summary plus the 7-8B stage-0 results (W only; the laptop merges by amendment)
  $PY - "$OUT" <<'PY'
import json, sys
from pathlib import Path
sys.path[:0] = ["scripts", "."]
import fa_e1 as E1, exp51_common as CM, fa_screen as FS
out = Path(sys.argv[1]); s = json.loads((E1.OUT / "stage0_summary.json").read_text())
for k in ("qwen7b", "llama8b"):
    m = {}
    for arm in E1.arms_for(k):
        recs = [r for r in (CM.read_json(E1.b0_path(out / "stage0", k, arm, "W", c)) for c in FS.stage0_ids()) if r]
        if recs:
            m[arm] = {"n": len(recs), "marker_rate": sum(r["marker"] for r in recs) / len(recs),
                      "s_per_row": round(sum(r["row_s"] for r in recs) / len(recs), 2)}
    if m:
        s["models"][k] = m
        s["gate"][k] = "PASS" if m.get("P1", {}).get("marker_rate", 0) >= E1.GATE_MIN else "not measurable"
(out / "stage0_stub_summary.json").write_text(json.dumps(s, indent=1) + "\n")
(E1.OUT / "stage0_summary.json").write_text(json.dumps(s, indent=1) + "\n")   # pod copy only
print(json.dumps({k: s["gate"].get(k) for k in ("qwen7b", "llama8b")}))
PY
  for km in gemma4b:P1 qwen7b:P1 qwen3b:P1fs; do
    k=${km%%:*}; a=${km##*:}; W=$(weights "$k") || { RC=6; continue; }
    set +e; timeout 900 $PY -u scripts/fa_e1_memcheck.py --model "$k" --arm "$a" --freeze "$FREEZE_FILE" \
      --out "$OUT/memcheck" ${W:+--weights "$W"} 2>&1 | filt | tee -a "$OUT/memcheck.log"; rc=${PIPESTATUS[0]}; set -e
    log "memcheck $k $a rc $rc (nonzero = over the A40 at the frozen layout: amend before any S56 output)"
  done
  for km in granite2b:P1 llama8b:P1 qwen3b_base:P1fs; do
    k=${km%%:*}; a=${km##*:}
    [ "$(left)" -gt 300 ] || { log "skipping $k $a: $(left) s left"; RC=8; continue; }
    W=$(weights "$k") || { RC=6; continue; }
    set +e; timeout "$(( $(left) - 30 ))" $PY -u scripts/fa_e1.py run --model "$k" --arms "$a" --split W --rows first:16 \
      --root "$OUT/stub" --device cuda --freeze "$FREEZE_FILE" ${W:+--weights "$W"} 2>&1 | filt | tee -a "$OUT/$k.log"
    rc=${PIPESTATUS[0]}; set -e
    log "stub run $k $a rc $rc at +$(( $(date +%s) - T0 )) s"
  done
else
  # pod copy of the gate file: the laptop summary + the stub's 7-8B stage 0 (GATE_SUMMARY), for fa_e1.require_gate
  if [ -n "${GATE_SUMMARY:-}" ]; then cp "$GATE_SUMMARY" runs/fa_e1/stage0_summary.json; log "gate summary from $GATE_SUMMARY"; fi
  # frozen fallback_swap, before any S56 output: FAILED (not measurable on the stub) -> the first of FALLBACKS whose
  # pod stage 0 passes the gate; none passes -> FAILED is dropped. The amendment becomes the run's freeze file.
  if [ -n "${FAILED:-}" ]; then
    FB=none
    for f in ${FALLBACKS:-}; do
      W=$(weights "$f") || { log "weights $f failed"; continue; }
      set +e; timeout "$(( $(left) - 60 ))" $PY -u scripts/fa_e1.py stage0 --model "$f" --root "$OUT/stage0" --device cuda \
        ${W:+--weights "$W"} 2>&1 | filt | tee -a "$OUT/$f.log"; rc=${PIPESTATUS[0]}; set -e
      g=$($PY scripts/fa_e1_amend_fallback.py merge --out "$OUT" --model "$f" 2>/dev/null | tail -1) || g=error
      log "fallback stage0 $f rc $rc gate $g at +$(( $(date +%s) - T0 )) s"
      [ "$g" = PASS ] && { FB=$f; break; }
    done
    AM=$($PY scripts/fa_e1_amend_fallback.py amend --out "$OUT" --parent "$FREEZE_FILE" --failed "$FAILED" \
      --fallback "$FB" 2>&1 | tail -1) || { log "amendment failed: $AM"; exit 5; }
    FREEZE_FILE=${AM%% *}; cp "$FREEZE_FILE" "$OUT/"; log "amendment ($FAILED -> $FB): $AM"
  fi
  ORDER=$($PY -c "import json; print(' '.join(json.load(open('$FREEZE_FILE'))['drop_order']))")
  for ka in $ORDER; do
    k=${ka%%:*}; a=${ka##*:}
    [ "$(left)" -gt 300 ] || { log "skipping $k $a: $(left) s left"; RC=8; continue; }
    W=$(weights "$k") || { log "weights $k failed"; RC=6; continue; }
    set +e; timeout "$(( $(left) - 30 ))" $PY -u scripts/fa_e1.py run --model "$k" --arms "$a" --split S56 \
      --root "$OUT/run" --device cuda --freeze "$FREEZE_FILE" ${W:+--weights "$W"} --deadline-s "$(( $(left) - 240 ))" \
      2>&1 | filt | tee -a "$OUT/$k.log"; rc=${PIPESTATUS[0]}; set -e
    log "$k $a rc $rc at +$(( $(date +%s) - T0 )) s"
    [ "$rc" = 0 ] || RC=$rc
  done
fi
log "pod done at +$(( $(date +%s) - T0 )) s (rc $RC): copy back $OUT"
exit $RC
