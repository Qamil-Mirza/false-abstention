#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD:$PWD/scripts MALLOC_ARENA_MAX=2 HF_HUB_OFFLINE=1
LOG=runs/fa_e2/sanity.log
echo "$(date '+%F %T') sanity start" >> $LOG
.venv/bin/python scripts/fa_e2_heads.py sanity >> $LOG 2>&1; echo "$(date '+%F %T') sanity rc=$?" >> $LOG
.venv/bin/python scripts/fa_e2_heads.py sanity-summary >> $LOG 2>&1; echo "$(date '+%F %T') summary rc=$?" >> $LOG
