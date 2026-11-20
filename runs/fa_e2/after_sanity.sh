#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD:$PWD/scripts MALLOC_ARENA_MAX=2 HF_HUB_OFFLINE=1
LOG=runs/fa_e2/sanity.log
while kill -0 2360560 2>/dev/null; do sleep 30; done
echo "$(date '+%F %T') timing start" >> $LOG
.venv/bin/python scripts/fa_e2_heads.py timing >> $LOG 2>&1; echo "$(date '+%F %T') timing rc=$?" >> $LOG
.venv/bin/python scripts/fa_e2_heads.py freeze >> $LOG 2>&1; echo "$(date '+%F %T') freeze rc=$?" >> $LOG
