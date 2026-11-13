#!/usr/bin/env bash
# stage 0, laptop, one family at a time (one model process at a time)
cd "$(dirname "$0")/../../.."
export HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts MALLOC_ARENA_MAX=2 HF_ENABLE_PARALLEL_LOADING=false
PY=/home/qamil-mirza/Code/llm-memctl/.venv/bin/python
for f in qwen3b llama3b gemma4b phi4mini; do
  echo "== $f $(date +%T)"
  nice -n 10 $PY -u scripts/fa_screen.py stage0 --family $f --arms P0,P1 2>&1 | grep -vE "Warning|warn\(|\[transformers\]|Loading weights"
  echo "== $f rc ${PIPESTATUS[0]} $(date +%T)"
done
