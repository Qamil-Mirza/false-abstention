#!/usr/bin/env bash
# E2 (Qwen) on W after `means` (Advisor's go, 2026-11-17): find (576 single-head zero arms, 158 note-then-refuse FA rows),
# dla (same rows), rank. One model process at a time; waits on the means PID.
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD:$PWD/scripts MALLOC_ARENA_MAX=2 HF_HUB_OFFLINE=1
LOG=runs/fa_e2/w_chain.log
while kill -0 2063199 2>/dev/null; do sleep 30; done
echo "$(date '+%F %T') means done: $(ls runs/fa_e2/W/head_means.npz 2>&1)" >> $LOG
for c in find dla rank; do
  echo "$(date '+%F %T') $c start" >> $LOG
  .venv/bin/python scripts/fa_e2_heads.py $c >> $LOG 2>&1
  echo "$(date '+%F %T') $c rc=$?" >> $LOG
done
echo "$(date '+%F %T') w chain done" >> $LOG
