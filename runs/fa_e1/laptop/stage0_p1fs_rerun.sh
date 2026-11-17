#!/usr/bin/env bash
# After the stage-0 chain: qwen3b and llama3b P1fs again in the ruled form (plain text, new exemplars). The old-form
# records are kept under P1fs_superseded_chat (chat template + the first exemplar set).
set -u
cd "$(dirname "$0")/../../.."
export PYTHONPATH=$PWD:$PWD/scripts MALLOC_ARENA_MAX=2 HF_ENABLE_PARALLEL_LOADING=false HF_HUB_OFFLINE=1
LOG=runs/fa_e1/laptop/stage0_chain.log
while kill -0 1671044 2>/dev/null; do sleep 30; done
for m in qwen3b llama3b; do
  d=runs/fa_e1/laptop/$m
  if [ -d $d/P1fs ] && [ ! -d $d/P1fs_superseded_chat ]; then mv $d/P1fs $d/P1fs_superseded_chat; fi
  echo "$(date '+%F %T') $m P1fs rerun start" >> $LOG
  .venv/bin/python scripts/fa_e1.py stage0 --model $m --arms P1fs >> $LOG 2>&1
  echo "$(date '+%F %T') $m P1fs rerun rc=$?" >> $LOG
done
.venv/bin/python scripts/fa_e1.py stage0-summary >> $LOG 2>&1
echo "$(date '+%F %T') p1fs rerun done" >> $LOG
