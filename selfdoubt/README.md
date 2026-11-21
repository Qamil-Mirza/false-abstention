# selfdoubt/ (shared tooling only)

The self-doubt project moved to its own repository on 2026-11-20 (split with `git filter-repo`; `HASHMAP.tsv` there
maps this repo's commit hashes to its own). What stays here is tooling that frozen false-abstention scripts and plan
files call by these paths, so the paths cannot change:

- `pod_launch.sh`, `pod_wait.sh`, `pod_key.sh`, `pod_preflight.sh`, `pod_ssh.py`: the RunPod launcher, waiter and
  account pre-flight (REST v2) used by every `scripts/*_plan*.env`;
- `check_numbers.py`, `check_refs.py`: the source-tag and reference checkers (`python -m selfdoubt.check_numbers`);
- `SPEND.md`: the spend log through 2026-11-20, frozen here (the live ledger moved with self-doubt).
