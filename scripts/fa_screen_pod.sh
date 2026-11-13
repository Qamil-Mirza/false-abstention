#!/usr/bin/env bash
# False-abstention cross-family screen, stage 1 pod (proposal rev 0a; D-89). Launched by selfdoubt/pod_launch.sh with
# WT=<this worktree> PLAN=scripts/fa_screen_plan.env; the Executor needs the user's own approval line in its pane and
# the user's account choice before any launch.
# Order: preflight (files, freeze sha, row shas) -> self-stop watchdog -> GPU -> install (transformers 5.17.0, as §55)
# -> per family: weights (Qwen / Phi: HF at the pinned revision; Llama / Gemma: the pinned snapshot's config and
# tokenizer files from the bundle + byte-identical safetensors from the ungated unsloth mirror, sha256 checked against
# the pinned files' LFS shas) -> scripts/fa_screen.py run (free generation 256 + answer step), deadline-bounded,
# resumable -> pod.done.
#   FAMILIES="qwen3b llama3b gemma4b phi4mini" ARMS=P0,P1 ROWS=all OUT=runs/fa_screen/pod RUN_S=... SELF_STOP_S=...
#   ENGINE=plan PYTHON=<laptop venv python>   # $0 rehearsal: no watchdog / GPU / install / download; weights from
#                                              # the laptop (LOCAL_WEIGHTS=1), device cpu, the same run commands
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false FA_ALLOW_DOWNLOAD=1
cd "$(dirname "$0")/.."
ENGINE="${ENGINE:-cuda}"; RUN_S="${RUN_S:-1500}"; SELF_STOP_S="${SELF_STOP_S:-}"; PY="${PYTHON:-python}"
OUT="${OUT:-runs/fa_screen/pod}"; FAMILIES="${FAMILIES:-qwen3b llama3b gemma4b phi4mini}"; ARMS="${ARMS:-P1,P0}"
ROWS="${ROWS:-all}"; DEVICE=cuda; [ "$ENGINE" = plan ] && DEVICE=cpu
FREEZE_SHA="${FREEZE_SHA:-}"; LAYOUT="${LAYOUT:-}"
WEIGHTS="${WEIGHTS:-/root/weights}"     # Llama / Gemma assembled dirs; must not be inside $OUT (copied back)
case "$(realpath -m "$WEIGHTS")/" in "$(realpath -m "$OUT")"/*) echo "WEIGHTS ($WEIGHTS) is inside OUT ($OUT)"; exit 3 ;; esac
mkdir -p "$OUT"; rm -f "$OUT/pod.done"
T0=$(date +%s); DEADLINE=$(( T0 + RUN_S ))
trap 'rc=$?; echo "exit=$rc engine=$ENGINE at $(date -u +%FT%TZ) total_s=$(( $(date +%s) - T0 ))" > "$OUT/pod.done"' EXIT
log() { echo "$(date -u +%T) $*" | tee -a "$OUT/pod.log"; }
left() { echo $(( DEADLINE - $(date +%s) )); }
log "fa_screen pod; engine $ENGINE; families '$FAMILIES'; arms $ARMS; rows $ROWS; run budget $RUN_S s; self-stop ${SELF_STOP_S:-none} s"

# unsloth mirrors at pinned revisions; each shard's sha256 must equal the pinned gated snapshot's LFS sha (2026-11-12)
declare -A MIRROR=( [llama3b]="unsloth/Llama-3.2-3B-Instruct@006f5dcd1393c3add266de40994ba96225e9689d"
                    [gemma4b]="unsloth/gemma-3-4b-it@bf46152c47f5dd20b896357cb51abc4c03b8ee8c" )
declare -A SHARDS=(
  [llama3b]="model-00001-of-00002.safetensors:13cbd6d16e927a0c5bad54102514e6e18b4a47b3a6eb911e39d678d328d19f55 model-00002-of-00002.safetensors:7b770216613ac5c34d7c54bdff1fa616bc4e338a9d0b20af6303e48c295ee23c"
  [gemma4b]="model-00001-of-00002.safetensors:eb5fd5e97ddd07b56778733e9653c07312529cb00980a318fc3e1c4e3b5a8f1f model-00002-of-00002.safetensors:fdde0e5aa5ced0fa203b3d50f4ab78168b7e3a3e08c6349f5cc9326666e1bb13" )

sha() { sha256sum "$1" | cut -d' ' -f1; }
for f in scripts/fa_screen.py scripts/exp51_engine.py scripts/exp51_common.py scripts/exp51_stage4.py scripts/exp55_prompts.py \
         memctl/analysis/families.py memctl/analysis/grade51.py memctl/analysis/why50.py memctl/analysis/jacobian.py \
         runs/fa_screen/freeze.json runs/exp55/rows_W.jsonl runs/exp54/cases54.jsonl runs/exp51/cases51_counts.json; do
  test -e "$f" || { log "missing $f"; exit 3; }; done
[ -n "$FREEZE_SHA" ] && [ "$(sha runs/fa_screen/freeze.json)" = "$FREEZE_SHA" ] || { log "freeze sha mismatch (or FREEZE_SHA unset)"; exit 3; }
[ "$(sha runs/exp55/rows_W.jsonl)" = fe3ad02263cab49bfc932317386376d89522d929dfb6a2d15cb79f954e9cbfb7 ] || { log "rows_W sha mismatch"; exit 3; }
(cd runs/fa_screen && sha256sum -c --quiet pod_files.sha256) || { log "bundled pinned-snapshot files: sha mismatch"; exit 3; }
for k in $FAMILIES; do case "$k" in llama3b|gemma4b)
  test -s "runs/fa_screen/pod_files/$k/config.json" && test -s "runs/fa_screen/pod_files/$k/tokenizer.json" \
    || { log "bundled config/tokenizer files for $k missing"; exit 3; } ;; esac; done

if [ "$ENGINE" = plan ]; then
  log "plan: no watchdog, GPU, install or download; device cpu; runner $PY"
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
  TORCH_VERSION=$($PY -c "import torch; print(torch.__version__)"); echo "torch==${TORCH_VERSION}" > "$OUT/constraints.txt"
  timeout 900 $PY -m pip install -q -c "$OUT/constraints.txt" "transformers==5.17.0" accelerate "huggingface_hub[hf_xet]" \
    numpy safetensors 2>&1 | tail -3
  $PY -c "import transformers; assert transformers.__version__ == '5.17.0'; print('transformers', transformers.__version__)" \
    | tee -a "$OUT/pod.log" || { log "install check failed"; exit 4; }
  $PY -m pip freeze 2>/dev/null > "$OUT/env.txt" || true
  log "install done at +$(( $(date +%s) - T0 )) s"
fi
export PYTHONPATH=$PWD:$PWD/scripts MALLOC_ARENA_MAX=2 HF_ENABLE_PARALLEL_LOADING=false
# (each run checks its family's chat ids for all 750 rows, its "unknown" set and its revision against the freeze)

weights() {  # weights <family>: prints the local dir to load (config + tokenizer + safetensors), or nothing (HF route)
  # The dir is under $WEIGHTS, OUTSIDE $OUT: the waiter tars and copies back all of $OUT before the DELETE timer, and
  # ~15 GB of shards could not transfer in that window (review 2026-11-12, Q7; rev 0c item 1).
  local k="$1"
  case "$k" in
    llama3b|gemma4b)
      local d="$WEIGHTS/$k"; mkdir -p "$d"; cp --update=none runs/fa_screen/pod_files/$k/* "$d/"
      local repo="${MIRROR[$k]%@*}" rev="${MIRROR[$k]#*@}"
      for x in ${SHARDS[$k]}; do
        local f="${x%%:*}" want="${x#*:}" try
        for try in 1 2; do
          # a shard is trusted only with its marker (written after a full sha256 match, holding its size); a partial
          # or corrupt copy from an earlier invocation has no marker or the wrong size: hash it, and re-fetch on mismatch
          if [ -s "$d/$f" ] && [ "$(cat "$d/.$f.ok" 2>/dev/null)" = "$(stat -Lc %s "$d/$f")" ]; then break; fi
          if [ -s "$d/$f" ] && [ "$(sha "$d/$f")" = "$want" ]; then stat -Lc %s "$d/$f" > "$d/.$f.ok"; break; fi
          rm -f "$d/$f" "$d/.$f.ok"
          [ "$try" = 2 ] && { echo "sha mismatch $k $f after a re-fetch" >&2; return 6; }
          case "${LOCAL_WEIGHTS:-}" in
            1) ln -sf "$(local_blob "$k" "$want")" "$d/$f" ;;                  # laptop: symlink (quick checks only)
            copy) cp "$(local_blob "$k" "$want")" "$d/$f" ;;                   # laptop rehearsal: a real copy
            *) $PY -c "import huggingface_hub as h; h.hf_hub_download('$repo', '$f', revision='$rev', local_dir='$d')" \
                 >&2 || return 6 ;;
          esac
        done
      done
      echo "$d" ;;
    *) echo "" ;;
  esac
}
local_blob() {  # laptop rehearsal only: the cached blob of the pinned gated snapshot
  local m; [ "$1" = llama3b ] && m=meta-llama--Llama-3.2-3B-Instruct || m=google--gemma-3-4b-it
  echo "$HOME/.cache/huggingface/hub/models--$m/blobs/$2"
}

RC=0
# Primary prompt first: pass 1 runs P1 (the primary for every family at stage 0) on all families, pass 2 runs P0
# (secondary), so a deadline stop costs secondary rows only. Weights stay on the container disk between passes.
for arm in ${ARMS//,/ }; do
for k in $FAMILIES; do
  [ "$(left)" -gt 300 ] || { log "skipping $k $arm: $(left) s left"; RC=8; continue; }
  t1=$(date +%s)
  W=$(weights "$k") || { log "weights for $k failed"; RC=6; continue; }
  log "$k $arm: weights ${W:-HF $k} ready at +$(( $(date +%s) - T0 )) s ($(( $(date +%s) - t1 )) s)"
  # laptop rehearsal: Gemma loads from its fp32 copy (a bf16 -> fp32 load does not fit the laptop); the assembled
  # directory above is still built and sha-checked
  [ "$ENGINE" = plan ] && [ "$k" = gemma4b ] && W=""
  set +e
  timeout "$(( $(left) - 30 ))" $PY -u scripts/fa_screen.py run --family "$k" --arms "$arm" --rows "$ROWS" \
    --root "$OUT/run" --device "$DEVICE" ${W:+--weights "$W"} ${LAYOUT:+--layout "$LAYOUT"} \
    --deadline-s "$(( $(left) - 240 ))" 2>&1 | grep -vE "Warning|warn\(|\[transformers\]|Loading weights" \
    | tee -a "$OUT/$k.log"; rc=${PIPESTATUS[0]}
  set -e
  log "$k $arm rc $rc at +$(( $(date +%s) - T0 )) s ($(( $(date +%s) - t1 )) s)"
  [ "$rc" = 0 ] || RC=$rc
done
done
log "pod done at +$(( $(date +%s) - T0 )) s (rc $RC): copy back $OUT"
exit $RC
