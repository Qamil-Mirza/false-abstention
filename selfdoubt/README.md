# selfdoubt/ (shared tooling only)

The self-doubt project moved to its own repository on 2026-11-20 (split with `git filter-repo`; `HASHMAP.tsv` there
maps this repo's commit hashes to its own). What stays here is tooling that frozen false-abstention scripts and plan
files call by these paths, so the paths cannot change:

- `check_numbers.py`, `check_refs.py`: the source-tag and reference checkers (`python -m selfdoubt.check_numbers`).

The RunPod launch tools (`pod_*.sh`, `pod_ssh.py`) and the frozen spend log (`SPEND.md`) left `main` on 2026-12-22.
They are in `archive/fa-raw/removed_code.tar.zst` and at commit `01ac6534c`.
