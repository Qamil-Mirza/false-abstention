#!/usr/bin/env bash
# E1 Task 2 step 6: laptop stage 0 (every arm, the 20 stage-0 W rows, batch 1, fp32 CPU) for the models <= 4B, one model
# process at a time. New models: weights fetched just before their run and their safetensors removed after (disk);
# tokenizer files stay. No FA / Uns / gold is computed (tc None).
set -u
cd "$(dirname "$0")/../../.."
export PYTHONPATH=$PWD:$PWD/scripts MALLOC_ARENA_MAX=2 HF_ENABLE_PARALLEL_LOADING=false
PY=.venv/bin/python
LOG=runs/fa_e1/laptop/stage0_chain.log
drop_weights() {   # remove a model's downloaded safetensors (blobs + snapshot links), keep tokenizer/config files
  $PY - "$1" <<'PY'
import sys, os
from pathlib import Path
import fa_e1 as E
k = sys.argv[1]
if E.REGISTRY[k]["route"] == "mirror":
    for p in E.LLAMA_BASE_DIR.glob("*.safetensors"): p.unlink(); print("removed", p)
    sys.exit(0)
snap = E.snapshot(k)
for p in snap.glob("*.safetensors"):
    blob = p.resolve(); p.unlink(); blob.unlink(missing_ok=True); print("removed", p.name)
PY
}
for m in qwen3b llama3b gemma4b phi4mini olmo1b granite2b smol3b falcon3b qwen3b_base llama3b_base; do
  new=0; case $m in olmo1b|granite2b|smol3b|falcon3b|qwen3b_base|llama3b_base) new=1;; esac
  echo "$(date '+%F %T') $m start (new=$new) free=$(df -h . | tail -1 | awk '{print $4}')" >> $LOG
  if [ $new = 1 ]; then HF_HUB_OFFLINE=0 $PY scripts/fa_e1.py fetch --model $m --with-weights >> $LOG 2>&1 || { echo "$m fetch FAILED" >> $LOG; continue; }; fi
  HF_HUB_OFFLINE=1 $PY scripts/fa_e1.py stage0 --model $m >> $LOG 2>&1; rc=$?
  echo "$(date '+%F %T') $m stage0 rc=$rc" >> $LOG
  if [ $new = 1 ]; then drop_weights $m >> $LOG 2>&1; fi
done
HF_HUB_OFFLINE=1 $PY scripts/fa_e1.py stage0-summary >> $LOG 2>&1
echo "$(date '+%F %T') chain done" >> $LOG
